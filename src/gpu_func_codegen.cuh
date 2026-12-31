#pragma once
#include "common.cuh"
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"
#include "gpu_decl_pass.cuh"
#ifdef GPUCC_ARCH_D_ONLY
#include "gpu_a64_bug.cuh"
#include "gpu_a64_jump.cuh"
#include "gpu_a64_pairs.cuh"
#include "gpu_a64_atomic.cuh"
#include "gpu_a64_exclusive.cuh"
#include "gpu_a64_system.cuh"
#include "gpu_a64_format.cuh"
#include "gpu_a64_memory.cuh"
#include "gpu_a64_fp.cuh"
#endif

// ============================================================
// Arch C: Massively Parallel Function-Per-Thread C99 Compiler
// (Direct Single-Pass C99 Parser -> x86-64 SysV AMD64 Machine Code)
// ============================================================
// All per-function mutable tables live in a VRAM FuncScratch workspace
// (zero large stack arrays -> tiny CUDA stack, handles giant functions like sqlite3VdbeExec!).

static constexpr uint32_t FC_MAX_LOCALS   = 2048;
static constexpr uint32_t FC_MAX_SCOPES   = 64;
// Generated dispatchers can contain more than a thousand distinct arms.
// Budget for a break or a return from every arm, including the default.
static constexpr uint32_t FC_MAX_CASES    = 1536;
static constexpr uint32_t FC_MAX_BREAKS   = FC_MAX_CASES + 1;
static constexpr uint32_t FC_MAX_CONTS    = 512;
static constexpr uint32_t FC_MAX_SWITCHES = 32;
static constexpr uint32_t FC_MAX_LOOPS    = 64;
static constexpr uint32_t FC_MAX_LABELS   = 512;
static constexpr uint32_t FC_MAX_GOTOS    = 1024;
static constexpr uint32_t FC_MAX_RETS     = FC_MAX_CASES + 1;

struct SwitchCaseRec {
    int64_t  val;
    uint32_t target_pos;  // code offset of case body
    uint8_t  has_upper;   // ARM64 range stores its upper endpoint in the next record
};

struct SwitchFrame {
    uint32_t dispatch_jmp; // jmp from switch(expr) to dispatch table at end
    uint32_t case_start;
    uint32_t case_count;
    int32_t  default_pos;  // -1 if none
    uint32_t break_start;
    uint32_t expr_tid;
    int32_t  expr_slot;    // rbp offset holding switch value
};

struct LoopFrame {
    uint32_t break_start;
    uint32_t cont_start;
    bool     is_switch;    // if true, break targets switch, continue searches outer loop!
    uint32_t local_base;   // num_locals at loop/switch body entry (for __attribute__((cleanup)))
};

struct LabelRec {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t code_pos;
    uint32_t inline_id;
};

struct GotoPatch {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t jmp_disp_at;
    uint32_t inline_id;
};

struct FuncProf {
    uint64_t clk_const;
    uint64_t clk_inval;
    uint64_t clk_inline;
    uint64_t clk_asm;
    uint64_t clk_assign_rw;
    uint64_t clk_decl;
    uint64_t clk_sym;
    uint64_t clk_type_probe;
    uint32_t cnt_const;
    uint32_t cnt_inval;
    uint32_t toks_inval;
    uint32_t cnt_inl1;
    uint32_t cnt_inl4;
    uint32_t toks_inl;
    uint32_t cnt_asm;
    uint32_t cnt_assign_rw;
    uint32_t cnt_decl;
    uint32_t cnt_sym;
    uint32_t cnt_type_probe;
    uint32_t in_const_depth;
};

struct ConstMemoEntry {
    uint32_t s;
    uint32_t e;
    uint32_t epoch;
    uint8_t  status;       // 0=empty, 1=pure_true, 2=pure_false, 3=bool_true_nose, 4=bool_true_se, 5=bool_false
    uint8_t  is_bool_expr; // 1 if top-level || / && / ! -> guaranteed C99 type int (TID_I32)
    uint16_t pad;
    int64_t  val;
};

struct FieldCacheEntry {
    uint32_t agg_tid;
    uint32_t name_len;
    uint32_t extra_off;
    uint32_t pad;
    uint64_t name_hash;
    FieldRec field;
};

struct SymCacheEntry {
    uint64_t name_hash;
    uint32_t name_len;
    int32_t  sid;
    uint32_t epoch;
    uint32_t pad;
};

struct FuncScratch {
    // Hot per-function prefix (~6 KB contiguous -> L1D/L2 resident for 99% of functions!)
    int16_t           local_hash[256];
    uint32_t          scope_base[FC_MAX_SCOPES];
    uint32_t          ltypedef_base[FC_MAX_SCOPES];
    int32_t           scope_frame_base[FC_MAX_SCOPES];
    uint32_t          scope_label_base[FC_MAX_SCOPES];
    uint16_t          const_local_list[64];
    uint32_t          if_jmp_sp;
    uint32_t          memo_epoch;
    uint32_t          cache_epoch;
    FieldCacheEntry   field_cache[64];
    SymCacheEntry     sym_cache[64];
    LocalVar          locals[FC_MAX_LOCALS];
    // Cold / large-function-only arrays
    LocalTypedefEntry ltypedefs[128];
    uint32_t          break_patches[FC_MAX_BREAKS];
    uint32_t          cont_patches[FC_MAX_CONTS];
    SwitchCaseRec     cases[FC_MAX_CASES];
    SwitchFrame       switches[FC_MAX_SWITCHES];
    LoopFrame         loops[FC_MAX_LOOPS];
    LabelRec          labels[FC_MAX_LABELS];
    GotoPatch         gotos[FC_MAX_GOTOS];
    uint32_t          ret_patches[FC_MAX_RETS];
    uint32_t          if_end_jmps[512];
    ConstMemoEntry    const_memo[256];
    char              asm_tpl[4096];
    char              asm_inst[8192];
    DeclScratch       dscr;
    FuncProf          prof_buf;
};

// Expression result metadata
struct ExprVal {
    uint32_t type_id;
    bool     is_lval;
    uint8_t  bit_off;
    uint8_t  bit_width;
    uint8_t  addr_space; // 0=normal, 1=__seg_gs, 2=__seg_fs
};

#ifdef GPUCC_ARCH_D_ONLY
static constexpr uint32_t PAR_MAX_FUNCS           = 256;
static constexpr uint32_t PAR_MAX_CHUNKS_PER_FUNC = 32;
static constexpr uint32_t PAR_MIN_FUNC_TOKS       = 1000;
static constexpr uint32_t PAR_MIN_REGION_TOKS     = 650;
static constexpr uint32_t PAR_TARGET_CHUNK_TOKS   = 600;
static constexpr uint32_t DEF_STATIC_CAP          = 256;

struct DeferredLocalStaticInit {
    uint32_t tu_id;
    uint32_t doff;
    uint32_t decl_tid;
    uint32_t brace_pos;
    uint32_t rb_pos;
    uint32_t arr_len;
    uint8_t  in_pch;
    uint16_t  ssec;
    uint16_t pad;
};

enum ParSplitMode : uint8_t {
    PAR_NONE    = 0,
    PAR_SWITCH  = 1,
    PAR_IFCHAIN = 2,
    PAR_SEQ     = 3,
};

struct ParChunkResult {
    uint32_t par_fid;
    uint32_t chunk_idx;
    uint32_t tok_start;
    uint32_t tok_end;
    uint32_t ir_off;
    uint32_t ir_len;
    int32_t  frame_used;
    int32_t  default_pos;
    uint32_t num_cases;
    uint32_t num_breaks;
    uint32_t num_exits;
    uint32_t num_conts;
    uint32_t num_rets;
    uint32_t num_labels;
    uint32_t num_gotos;
    uint32_t abort_flag;
    int32_t  err_code;
    uint32_t ended_dead;

    SwitchCaseRec cases[256];
    uint32_t      break_patches[256];
    uint32_t      exit_patches[128];
    uint32_t      cont_patches[128];
    uint32_t      ret_patches[128];
    LabelRec      labels[128];
    GotoPatch     gotos[256];
};

struct ParFuncDesc {
    uint32_t jid;
    uint8_t  mode;
    uint8_t  has_outer_loop;
    uint8_t  has_const_local;
    uint8_t  skel_needs_guard;
    uint32_t split_lbrace;
    uint32_t split_rbrace;
    uint32_t seq_start_tok;
    uint32_t seq_end_tok;
    uint32_t num_chunks;
    uint32_t chunk_base;
    uint32_t chunk_start[PAR_MAX_CHUNKS_PER_FUNC];
    uint32_t chunk_end[PAR_MAX_CHUNKS_PER_FUNC];

    // Filled by Skeleton Pass:
    uint32_t skel_ok;
    uint32_t skel_ir_off;
    uint32_t skel_ir_len;
    uint32_t hole_ir_pos;
    uint32_t suffix_skel_pos;
    uint32_t frame_imm_at;
    uint32_t skel_guard_at;
    uint32_t sw_j_disp;
    int32_t  sw_expr_slot;
    uint32_t sw_expr_tid;
    int32_t  skel_frame_used;
    uint32_t skel_epi_pos;
    uint32_t skel_cont_pos;
    uint32_t skel_brk_pos;
    uint32_t skel_num_labels;
    uint32_t skel_num_gotos;
    uint32_t ret_tid;
    int32_t  sret_rbp_off;
    int32_t  rsa_rbp_off;
    uint32_t va_gp_start;
    uint32_t va_fp_start;
    int32_t  va_overflow_off;
    uint32_t snap_num_locals;
    uint32_t snap_num_ltypedefs;
    uint32_t snap_scope_depth;
    uint32_t snap_num_const_locals;
    int32_t  snap_branch_depth;

    LocalVar          snap_locals[FC_MAX_LOCALS];
    int16_t           snap_local_hash[256];
    LocalTypedefEntry snap_ltypedefs[128];
    uint32_t          snap_scope_base[FC_MAX_SCOPES];
    uint32_t          snap_ltypedef_base[FC_MAX_SCOPES];
    uint16_t          snap_const_local_list[64];
    LabelRec          skel_labels[FC_MAX_LABELS];
    GotoPatch         skel_gotos[FC_MAX_GOTOS];
};
#endif

template <typename AsmT = X64Asm, bool ENABLE_INLINE_ASM = false, bool KERNEL_MODEL = true>
struct FuncCompilerT {
    TokCursor    cur;
    const TokenStreamSoA* wave_ts;
    const TokenStreamSoA* pch_ts;
    TuEnv*       env;
    AsmT         a;
    FuncScratch* sc;
    int16_t*         local_hash_ptr;
    SymCacheEntry*   sym_cache_ptr;
    FieldCacheEntry* field_cache_ptr;
    uint32_t         sym_cache_mask;
    uint32_t         field_cache_mask;
    uint32_t         func_sym_id;
    uint32_t     func_type_id;
    uint32_t     ret_tid;
    int32_t      sret_rbp_off;   // non-zero if returning >16B struct via hidden RDI ptr
    int32_t      rsa_rbp_off;    // non-zero if variadic (176-byte Reg Save Area at [rbp + rsa_rbp_off])
    uint32_t     va_gp_start;
    uint32_t     va_fp_start;
    int32_t      va_overflow_off;

    int32_t      frame_used;     // positive bytes allocated below rbp
    bool         needs_guard;
    int32_t      max_frame_used; // peak frame_used across scope/call slot reuse
    uint32_t     num_locals;
    uint32_t     num_ltypedefs;
    uint32_t     scope_depth;
    uint32_t     num_breaks;
    uint32_t     num_conts;
    uint32_t     num_cases;
    uint32_t     switch_depth;
    uint32_t     loop_depth;
    uint32_t     num_labels;
    uint32_t     num_gotos;
    uint32_t     num_rets;
    uint32_t     static_seq;
    uint32_t     asm_seq;
    uint32_t     inline_depth;
    uint32_t     inline_seq;     // monotonic unique ID per inlined helper call (disambiguates C labels in asm goto!)
    uint32_t     cur_inline_id;  // 0 = top-level function, >0 = active inlined helper instance
    uint32_t     fn_local_base;  // local base of current function / inlined helper (for return cleanups)
    int32_t      branch_depth;
    bool         stmt_terminated;
    unsigned     sizeof_divisor_pos, sizeof_element_bytes;
    bool         has_any_const_local; // O(1) guard for invalidate_mutated_locals!
    bool         has_any_cleanup;     // O(1) guard for has_cleanup_in!
    uint32_t     num_const_locals;    // tracked known_kind==1 locals in sc->const_local_list
    uint64_t     const_local_bloom;   // 64-bit bloom filter of known_kind==1 local name_hashes!
    uint32_t     tu_id;
    uint32_t     const_local_gen;     // bumped when a new known_kind==1 local is added
    uint32_t     last_inval_gen;      // const_local_gen at last scan
    uint32_t     last_inval_end;      // exclusive token end already scanned for last_inval_gen
    uint32_t     const_memo_epoch;    // bumped whenever cur.ts or any known_kind==1 local changes
    uint32_t     cache_epoch;         // epoch for field_cache & sym_cache (zero per-func clears!)
    int32_t      err_code;
    uint64_t     warnings;
    A64InlineTrace* inline_trace;
    FuncProf*    prof;
#ifdef GPUCC_ARCH_D_ONLY
    ParFuncDesc*             par_desc;
    ParChunkResult*          par_chunk_res;
    DeferredLocalStaticInit* d_def_static;
    uint32_t*                d_def_static_cnt;
    uint32_t                 par_root_scope_depth;
    uint32_t                 parse_jid;
    uint32_t                 parse_gen;
    uint32_t                 parse_chunk_order;
    bool                     par_in_chunk;
    bool                     par_chunk_abort;
    bool                     par_ifchain_top;
    bool                     par_ifchain_has_more;
#endif

    __device__ __forceinline__ bool is_kernel_model() const {
        if constexpr (!KERNEL_MODEL) return false;
        return (env->compile_flags & CF_KERNEL_MODEL) != 0;
    }

    __device__ __forceinline__ uint32_t memo_idx(uint32_t s, uint32_t e) const {
        return ((s * 2654435761u) ^ (e * 40503u)) & 255u;
    }
    __device__ __forceinline__ void bump_const_memo() {
        const_memo_epoch++;
    }
    __device__ __forceinline__ void register_const_local(uint32_t idx) {
        has_any_const_local = true;
        const_local_gen++;
        const_memo_epoch++;
        const_local_bloom |= (1ULL << (sc->locals[idx].name_hash & 63u));
        if (num_const_locals < 64u) sc->const_local_list[num_const_locals++] = (uint16_t)idx;
        else num_const_locals = 65u; // overflow sentinel -> scan locals[]
    }

    __device__ __noinline__ void invalidate_mutated_locals(uint32_t s, uint32_t e) {
        if (!has_any_const_local || num_locals == 0 || s >= e) return;
        uint64_t pt0 = prof ? clock64() : 0ULL;
        // Fast O(k) invalidation in non-kernel C99 builds (C99 doesn't rely on cross-loop mutable local const folding!)
        if (!is_kernel_model()) {
            if (num_const_locals <= 64u) {
                for (uint32_t i = 0; i < num_const_locals; i++) {
                    uint32_t li = sc->const_local_list[i];
                    if (li < num_locals && (sc->locals[li].known_kind == 1 || sc->locals[li].known_kind == 2)) sc->locals[li].known_kind = 0;
                }
            } else {
                for (uint32_t i = 0; i < num_locals; i++) {
                    if (sc->locals[i].known_kind == 1 || sc->locals[i].known_kind == 2) sc->locals[i].known_kind = 0;
                }
            }
            num_const_locals = 0;
            has_any_const_local = false;
            const_local_bloom = 0ULL;
            const_memo_epoch++;
            if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
            return;
        }
        if constexpr (KERNEL_MODEL) {
        // Kernel mode: verify at least one known_kind==1 local is still live + build 64-bit hash bloom filter!
        bool any_k1 = false;
        uint64_t cl_bloom = 0ULL;
        if (num_const_locals <= 64u) {
            uint32_t w = 0;
            for (uint32_t i = 0; i < num_const_locals; i++) {
                uint32_t li = sc->const_local_list[i];
                if (li < num_locals && (sc->locals[li].known_kind == 1 || sc->locals[li].known_kind == 2)) {
                    sc->const_local_list[w++] = (uint16_t)li;
                    cl_bloom |= (1ULL << (sc->locals[li].name_hash & 63u));
                    any_k1 = true;
                }
            }
            num_const_locals = w;
        } else {
            for (uint32_t i = 0; i < num_locals; i++) {
                if (sc->locals[i].known_kind == 1 || sc->locals[i].known_kind == 2) {
                    cl_bloom |= (1ULL << (sc->locals[i].name_hash & 63u));
                    any_k1 = true;
                }
            }
        }
        if (!any_k1) {
            has_any_const_local = false;
            if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
            return;
        }
        // Amortized O(N) scan: skip tokens already scanned for this exact const_local_gen!
        uint32_t lim = (e - s > 4096u) ? (s + 4096u) : e;
        uint32_t scan_s = s;
        if (last_inval_gen == const_local_gen && last_inval_end > s) {
            if (last_inval_end >= lim) {
                if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
                return;
            }
            scan_s = last_inval_end;
        }
        last_inval_gen = const_local_gen;
        last_inval_end = lim;
        if (prof) prof->toks_inval += (lim - scan_s);
        bool any_cleared = false;
        for (uint32_t p = scan_s; p < lim; p++) {
            if (__ldg(cur.kinds + p) == TK_IDENT) {
                uint8_t pk = (p > s) ? __ldg(cur.kinds + p - 1) : 0;
                uint8_t nk = (p + 1 < lim) ? __ldg(cur.kinds + p + 1) : 0;
                bool mut = (pk == TK_AMP || pk == TK_INC || pk == TK_DEC) ||
                           (nk == TK_INC || nk == TK_DEC || (nk >= TK_ASSIGN && nk <= TK_OR_ASSIGN));
                if (mut) {
                    uint64_t vh = __ldg(cur.vals + p);
                    if (((cl_bloom >> (vh & 63u)) & 1ULL) == 0ULL) continue;
                    int32_t li = find_local(vh, cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p));
                    if (li >= 0 && (sc->locals[li].known_kind == 1 || sc->locals[li].known_kind == 2)) {
                        sc->locals[li].known_kind = 0;
                        any_cleared = true;
                    }
                }
            }
        }
        if (any_cleared) const_memo_epoch++;
        if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
        }
    }

    __device__ uint8_t second_result_reg() const {
        return (env->compile_flags & CF_AARCH64) ? RSI : RDX; // x1 versus %rdx
    }

    // Never read beyond a short result object, which can end at a page boundary.
    __device__ void return_word(uint8_t dst, int off, unsigned size) {
        if (!(env->compile_flags & CF_AARCH64) || size >= 8) a.mov_rm64(dst, R10, off);
        else if (size == 4) a.mov_rm32(dst, R10, off);
        else if (size == 2) a.movzx_rm16(dst, R10, off);
        else {
            a.movzx_rm8(dst, R10, off + size - 1);
            while (--size) {
                a.shl_i64(dst, 8);
                a.movzx_rm8(R11, R10, off + size - 1);
                a.or_rr64(dst, R11);
            }
        }
    }

    __device__ inline int32_t alloc_stack(uint32_t size, uint32_t align) {
        if (align < 8) align = 8;
        if (size == 0) size = 8;
        frame_used = (int32_t)(((uint32_t)frame_used + size + align - 1u) & ~(align - 1u));
        if (frame_used > max_frame_used) max_frame_used = frame_used;
        return -frame_used;
    }

    __device__ inline uint32_t tag_cur_off(uint32_t off) const {
        if (pch_ts && cur.ts == pch_ts && !(off & 0xC0000000u)) return off | 0x40000000u;
        return off;
    }

    // Cache the value after assignment conversion, before any subsequent
    // integer promotion. A wider initializer can lose high bits on store.
    __device__ static __forceinline__ int64_t stored_const(const TypeRec& t, int64_t value) {
        if (!ty_is_int(t)) return value;
        if (t.kind == TY_BOOL) return value != 0;
        if (t.size == 1) return t.is_unsigned ? (uint8_t)value : (int8_t)value;
        if (t.size == 2) return t.is_unsigned ? (uint16_t)value : (int16_t)value;
        if (t.size == 4) return t.is_unsigned ? (int64_t)(uint32_t)value : (int32_t)value;
        return value;
    }

    __device__ inline void add_local(uint64_t nh, uint32_t no, uint32_t nl, uint32_t tid, int32_t rbp_off, uint8_t kind, int64_t eval = 0, uint8_t known_kind = 0, int32_t known_sym_id = -1) {
        if (num_locals < FC_MAX_LOCALS) {
            uint32_t idx = num_locals++;
            uint32_t b = (uint32_t)(nh & 255u);
            LocalVar& lv = sc->locals[idx];
            lv.name_hash    = nh;
            lv.name_off     = tag_cur_off(no);
            lv.name_len     = nl;
            lv.type_id      = tid;
            lv.rbp_off      = rbp_off;
            lv.kind         = kind;
            if (kind==0 && (known_kind==1 || known_kind==2) && env->types[tid].is_atomic) known_kind=0;
            lv.known_kind   = known_kind;
            if (known_kind == 1 || known_kind == 2) register_const_local(idx);
            if (kind == 0 && known_kind == 4 && known_sym_id >= 0) has_any_cleanup = true;
            lv.prev_local   = local_hash_ptr[b];
            lv.known_sym_id = known_sym_id;
            lv.enum_val     = known_kind == 1 ? stored_const(env->types[tid], eval) : eval;
            local_hash_ptr[b] = (int16_t)idx;
        }
    }

    __device__ inline bool has_cleanup_in(uint32_t target) const {
        if (!has_any_cleanup) return false;
        for (int32_t i = (int32_t)num_locals - 1; i >= (int32_t)target; i--) {
            if (sc->locals[i].kind == 0 && sc->locals[i].known_kind == 4 && sc->locals[i].known_sym_id >= 0) return true;
        }
        return false;
    }

    __device__ __noinline__ void emit_cleanups_down_to(uint32_t target) {
        for (int32_t i = (int32_t)num_locals - 1; i >= (int32_t)target; i--) {
            const LocalVar& lv = sc->locals[i];
            if (lv.kind == 0 && lv.known_kind == 4 && lv.known_sym_id >= 0) {
                uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8;
                a.lea(RAX, RBP, lv.rbp_off, lsz);
                int32_t tmp = alloc_stack(8, 8);
                a.mov_mr64(RBP, tmp, RAX);
                a.mov_rr64(R11, RSP);
                a.sub_ri64(RSP, 16);
                a.and_ri64(RSP, -16);
                a.mov_mr64(RSP, 0, R11);
                a.mov_rm64(RDI, RBP, tmp);
                a.call_sym((uint32_t)lv.known_sym_id);
                a.mov_rm64(RSP, RSP, 0);
            }
        }
    }

    __device__ inline void push_scope() {
        if (scope_depth < FC_MAX_SCOPES) {
            sc->scope_base[scope_depth] = num_locals;
            sc->ltypedef_base[scope_depth] = num_ltypedefs;
            sc->scope_frame_base[scope_depth] = frame_used;
            sc->scope_label_base[scope_depth] = num_labels;
            scope_depth++;
        }
    }
    __device__ inline void pop_scope(bool run_cleanups = true, bool reclaim_frame = true) {
        if (scope_depth > 0) {
            scope_depth--;
            uint32_t target = sc->scope_base[scope_depth];
            if (run_cleanups && !stmt_terminated && has_cleanup_in(target)) {
                emit_cleanups_down_to(target);
            }
            bool popped_const = false;
            while (num_locals > target) {
                num_locals--;
                if (sc->locals[num_locals].known_kind == 1) popped_const = true;
                uint32_t b = (uint32_t)(sc->locals[num_locals].name_hash & 255u);
                local_hash_ptr[b] = sc->locals[num_locals].prev_local;
            }
            if (popped_const) const_memo_epoch++;
            num_ltypedefs = sc->ltypedef_base[scope_depth];
            if (reclaim_frame && scope_depth >= 1u &&
                num_labels == sc->scope_label_base[scope_depth] &&
                frame_used > sc->scope_frame_base[scope_depth]) {
                frame_used = sc->scope_frame_base[scope_depth];
            }
        }
    }
    __device__ inline LocalTypedefTable get_ltabs() const {
        return {sc->ltypedefs, num_ltypedefs, sc->locals, local_hash_ptr, env};
    }

    __device__ inline int32_t find_local(uint64_t h, const char* /*nm*/, uint32_t len) const {
        int32_t i = (int32_t)local_hash_ptr[(uint32_t)(h & 255u)];
        while (i >= 0) {
            const LocalVar& lv = sc->locals[i];
            if (lv.name_hash == h && lv.name_len == len) {
                return i;
            }
            i = (int32_t)lv.prev_local;
        }
        return -1;
    }

    __device__ __forceinline__ int32_t find_global_sym_cached(uint64_t h, const char* nm, uint32_t nl) const {
        SymCacheEntry& ce = sym_cache_ptr[(uint32_t)h & sym_cache_mask];
        if (ce.epoch == cache_epoch && ce.sid >= 0 && ce.name_hash == h && ce.name_len == nl) return ce.sid;
        int32_t sid = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, h, nm, nl);
        if (sid >= 0) { ce.name_hash = h; ce.name_len = nl; ce.sid = sid; ce.epoch = cache_epoch; }
        return sid;
    }

    __device__ __forceinline__ bool find_field_cached(uint32_t agg_tid, uint64_t h, const char* nm, uint32_t nl,
                                                      FieldRec& out_f, uint32_t& out_ex) const {
        FieldCacheEntry& fe = field_cache_ptr[(((agg_tid * 2654435761u) ^ (uint32_t)h) & field_cache_mask)];
        if (fe.pad == cache_epoch && fe.agg_tid == agg_tid && fe.name_hash == h && fe.name_len == nl) {
            out_f = fe.field; out_ex = fe.extra_off; return true;
        }
        if (tu_find_field(*env, cur.ts->d_src, agg_tid, h, nm, nl, out_f, out_ex)) {
            fe.agg_tid = agg_tid; fe.name_len = nl; fe.extra_off = out_ex; fe.pad = cache_epoch; fe.name_hash = h; fe.field = out_f;
            return true;
        }
        return false;
    }

    __device__ inline bool is_local_or_global_type_start() const {
        uint8_t k0 = cur.kind();
        // O(1) fast-reject for statements that can NEVER start a local declaration!
        if (k0 == TK_IF || k0 == TK_WHILE || k0 == TK_FOR || k0 == TK_DO || k0 == TK_SWITCH ||
            k0 == TK_CASE || k0 == TK_DEFAULT || k0 == TK_RETURN || k0 == TK_GOTO || k0 == TK_BREAK ||
            k0 == TK_CONTINUE || k0 == TK_LBRACE || k0 == TK_SEMI || k0 == TK_ASM || k0 == TK_LPAREN ||
            k0 == TK_STAR || k0 == TK_INC || k0 == TK_DEC) return false;
        if (k0 == TK_IDENT) {
            uint8_t k1 = cur.kind(1);
            if (k1 == TK_ARROW || k1 == TK_DOT || k1 == TK_LBRACK || k1 == TK_COLON ||
                k1 == TK_INC || k1 == TK_DEC || (k1 >= TK_ASSIGN && k1 <= TK_OR_ASSIGN)) return false;
            if (k1 == TK_LPAREN) {
                if ((env->compile_flags & CF_AARCH64) && cur.tok_val()==decl_fnv1a_cstr("_Atomic")) return true;
                uint8_t k2 = cur.kind(2);
                if (k2 != TK_STAR && k2 != TK_LPAREN && k2 != TK_ATTRIBUTE &&
                    !(k2 == TK_IDENT && cur.kind(3) == TK_RPAREN)) return false;
            }
        }
        uint64_t pt0 = prof ? clock64() : 0ULL;
        bool res;
        if (k0 == TK_AUTO_TYPE) res = true;
        else if (k0 == TK_IDENT) {
            int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
            if (li >= 0) res = (sc->locals[li].kind == 2); // local typedef (shadows global!)
            else res = is_type_start(cur, *env);
        } else {
            res = is_type_start(cur, *env);
        }
        if (prof) { prof->clk_type_probe += (clock64() - pt0); prof->cnt_type_probe++; }
        return res;
    }

    // ---- Strict Compile-Time Integer Constant Checker & Dead-Branch Skippers ----
    struct ConstProfGuard {
        FuncProf* p;
        uint64_t  t0;
        __device__ __forceinline__ ConstProfGuard(FuncProf* pf)
            : p((pf && pf->in_const_depth == 0) ? pf : nullptr), t0(0) {
            if (p) { p->in_const_depth++; t0 = clock64(); }
        }
        __device__ __forceinline__ ~ConstProfGuard() {
            if (p) { p->in_const_depth--; p->clk_const += (clock64() - t0); p->cnt_const++; }
        }
    };
    __device__ __forceinline__ void peel_outer_parens(uint32_t& s, uint32_t& e) const {
        const uint32_t* dm = cur.ts->d_match;
        while (s + 1 < e && __ldg(cur.kinds + s) == TK_LPAREN && __ldg(cur.kinds + e - 1) == TK_RPAREN) {
            if (dm) {
                uint32_t m = __ldg(dm + s);
                if (m != UINT32_MAX) {
                    if (m == e - 1) { s++; e--; continue; }
                    break;
                }
            }
            int d = 0; bool encloses = true;
            for (uint32_t p = s; p < e - 1; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN) d++;
                else if (k == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
            }
            if (encloses) { s++; e--; } else break;
        }
    }

    // Zero-ABI-call iterative Shunting-Yard integer constant evaluator for pure arithmetic ranges!
    // Returns: 1 = evaluated cleanly (out_val set), 0 = definitely impure (runtime var/call), -1 = needs ConstEval fallback.
    __device__ __noinline__ int try_eval_fast_const(uint32_t s, uint32_t e, int64_t& out_val) const {
        int64_t vst[24];
        // Keep the promoted type at each step. Widening to int64_t before
        // folding can reverse a branch under -fno-strict-overflow, e.g.
        // INT_MAX + 1 < 0. ConstEval wraps via unsigned arithmetic.
        uint8_t vct[24];
        uint8_t ost[24];
        int vsp = 0, osp = 0;
        bool expect_val = true;
        // Only the guarded reduction loops pop operators. Every slot below
        // osp was written by a bounded push, including '(' markers.
        auto apply_op = [&](uint8_t op) -> bool {
            if (op >= 30) {
                if (vsp < 1) return false;
                ConstEval::ce_apply_unary(op, vst[vsp - 1], vct[vsp - 1]);
                return true;
            }
            if (vsp < 2) return false;
            --vsp;
            if ((op == 3 || op == 4) && !vst[vsp]) return false;
            ConstEval::ce_apply_binary(op, vst[vsp - 1], vct[vsp - 1], vst[vsp], vct[vsp]);
            return true;
        };
        for (uint32_t p = s; p < e; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (expect_val) {
                if (k == TK_INT) {
                    if (vsp >= 24) return -1;
                    vst[vsp] = (int64_t)__ldg(cur.vals + p);
                    vct[vsp] = ConstEval::ce_int_lit_ct((uint64_t)vst[vsp], __ldg(cur.ts->d_flags + p));
                    vsp++; expect_val = false;
                } else if (k == TK_CHAR) {
                    if (vsp >= 24) return -1;
                    vst[vsp] = (int64_t)__ldg(cur.vals + p);
                    vct[vsp] = ConstEval::ce_char_ct(*env, __ldg(cur.ts->d_flags + p));
                    vsp++; expect_val = false;
                } else if (k == TK_LPAREN) {
                    if (osp >= 24) return -1;
                    ost[osp++] = 0u; // OP_LPAREN
                } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                    if (osp >= 24) return -1;
                    ost[osp++] = (k == TK_PLUS) ? 30 : (k == TK_MINUS) ? 31 : (k == TK_TILDE) ? 32 : 33;
                } else if (k == TK_IDENT) {
                    uint64_t h = __ldg(cur.vals + p);
                    const char* nm = cur.src + __ldg(cur.offs + p);
                    uint32_t nl = __ldg(cur.lens + p);
                    int32_t li = find_local(h, nm, nl);
                    if (li >= 0) {
                        const LocalVar& lv = sc->locals[li];
                        if (lv.kind == 2 || vsp >= 24) return -1; // possible cast or full stack
                        if (!ConstEval::ce_local(*env, lv, vst[vsp], vct[vsp])) return 0;
                        vsp++; expect_val = false;
                    } else {
                        int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
                        if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) {
                            if (vsp >= 24) return -1;
                            vst[vsp] = env->syms[sid].val;
                            vct[vsp] = ConstEval::ce_enum_ct(vst[vsp]);
                            vsp++; expect_val = false;
                        } else if (sid >= 0 && (env->syms[sid].kind == SYM_TYPEDEF ||
                                                (env->syms[sid].kind == SYM_FUNC && env->syms[sid].is_inline_asm == 2))) {
                            return -1; // typedef cast or const-return helper -> ConstEval fallback
                        } else if (nl == 16u && h == decl_fnv1a_cstr("__builtin_strcmp") &&
                                   p + 1u < e && __ldg(cur.kinds + p + 1u) == TK_LPAREN &&
                                   dev_streq_cstr(nm, 16u, "__builtin_strcmp")) {
                            return -1; // compile-time string literal comparison -> is_range_pure_const fallback
                        } else {
                            return 0;  // runtime global / func / unknown!
                        }
                    }
                } else if (k == TK_STR || k == TK_FLOAT || k == TK_INC || k == TK_DEC ||
                           k == TK_LBRACE || k == TK_ASM || k == TK_GENERIC || k == TK_STAR || k == TK_AMP) {
                    return 0;
                } else {
                    return -1; // sizeof, cast keyword, __builtin_*, etc. -> ConstEval fallback
                }
            } else {
                if (k == TK_RPAREN) {
                    while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_op(ost[--osp])) return -1; }
                    if (osp == 0) return -1;
                    osp--; // pop OP_LPAREN
                } else {
                    uint8_t bop = ConstEval::ce_binary_op(k);
                    int pr = ConstEval::ce_prec(bop);
                    if (pr > 0) {
                        while (osp > 0 && ost[osp - 1] != 0u && ConstEval::ce_prec(ost[osp - 1]) >= pr) {
                            if (!apply_op(ost[--osp])) return -1;
                        }
                        if (osp >= 24) return -1;
                        ost[osp++] = bop;
                        expect_val = true;
                    } else if (k == TK_ARROW || k == TK_DOT || k == TK_LBRACK || k == TK_LPAREN ||
                               k == TK_INC || k == TK_DEC || k == TK_COMMA ||
                               (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) {
                        return 0;
                    } else {
                        return -1;
                    }
                }
            }
        }
        if (expect_val) return -1;
        while (osp > 0) {
            if (ost[osp - 1] == 0u) return -1;
            if (!apply_op(ost[--osp])) return -1;
        }
        if (vsp != 1) return -1;
        out_val = vst[0];
        return 1;
    }

    // Compare integer addresses cast to typeof(pointer) without reading
    // the pointer. Restrict the operands to literals so pointer arithmetic
    // (which depends on the pointee size) stays in normal code generation.
    __device__ bool typeof_address_literal(uint32_t s, uint32_t e) {
        peel_outer_parens(s, e);
        if (s+6 >= e || cur.kinds[s]!=TK_LPAREN || cur.kinds[s+1]!=TK_TYPEOF ||
            cur.kinds[s+2]!=TK_LPAREN || cur.kinds[s+3]!=TK_IDENT ||
            cur.kinds[s+4]!=TK_RPAREN || cur.kinds[s+5]!=TK_RPAREN) return false;
        int li=find_local(cur.vals[s+3],cur.src+cur.offs[s+3],cur.lens[s+3]);
        if (li<0 || env->types[sc->locals[li].type_id].kind!=TY_PTR) return false;
        s+=6;
        peel_outer_parens(s,e);
        if (s<e && (cur.kinds[s]==TK_MINUS || cur.kinds[s]==TK_PLUS)) ++s;
        return s+1==e && cur.kinds[s]==TK_INT;
    }

    __device__ __noinline__ bool is_range_pure_const(uint32_t s, uint32_t e, int64_t& out_val, int pdep = 0) {
        ConstProfGuard _pg(prof);
        if (pdep > 48 || s >= e || e - s > 131072) return false;
        uint32_t orig_s = s, orig_e = e;
        if (orig_e - orig_s >= 6u) {
            const ConstMemoEntry& me = sc->const_memo[memo_idx(orig_s, orig_e)];
            if (me.epoch == const_memo_epoch && me.s == orig_s && me.e == orig_e) {
                if (me.status == 1u) { out_val = me.val; return true; }
                if (me.status == 2u || me.status == 5u) return false;
            }
        }
        // O(1) fast path for 1-token expressions
        if (e - s == 1) {
            uint8_t k0 = __ldg(cur.kinds + s);
            if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                    if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                    return false;
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, __ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
                return false;
            }
            return false;
        }
        // O(1) peel outer wrapping parentheses `(...)` using d_match!
        peel_outer_parens(s, e);
        if (e - s == 1) {
            uint8_t k0 = __ldg(cur.kinds + s);
            if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                    if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                    return false;
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, __ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
                return false;
            }
            return false;
        }
        auto memo_store = [&](bool ok, int64_t v, uint8_t is_b) -> bool {
            if (orig_e - orig_s >= 6u) {
                sc->const_memo[memo_idx(orig_s, orig_e)] = {orig_s, orig_e, const_memo_epoch, ok ? (uint8_t)1u : (uint8_t)2u, is_b, 0u, v};
            }
            if (s != orig_s || e != orig_e) {
                if (e - s >= 6u) {
                    sc->const_memo[memo_idx(s, e)] = {s, e, const_memo_epoch, ok ? (uint8_t)1u : (uint8_t)2u, is_b, 0u, v};
                }
            }
            return ok;
        };
        const uint32_t* dm = cur.ts->d_match;
        // O(1) Fast-path for `__builtin_constant_p(arg)` (avoids full ConstEval on Linux `static_cpu_has` / `cpu_feature_enabled`!)
        if (dm && s + 3 < e && __ldg(cur.kinds + s) == TK_BUILTIN_CONSTANT_P &&
            __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
            int64_t dummy = 0;
            out_val = is_range_pure_const(s + 2, e - 1, dummy, pdep + 1) ? 1 : 0;
            return memo_store(true, out_val, 1);
        }
        // O(1) Fast-path for `__builtin_strcmp("lit1", "lit2")` (Linux `kernel/sched/fair.c`)
        if (s + 5 <= e && __ldg(cur.kinds + s) == TK_IDENT &&
            __ldg(cur.lens + s) == 16u && __ldg(cur.vals + s) == decl_fnv1a_cstr("__builtin_strcmp") &&
            __ldg(cur.kinds + s + 1) == TK_LPAREN && (!dm || __ldg(dm + s + 1) == e - 1) &&
            dev_streq_cstr(cur.src + __ldg(cur.offs + s), 16u, "__builtin_strcmp")) {
            TokCursor sc_cur{cur.ts, s, e, cur.dscr};
            int64_t cmp_v = 0;
            if (try_parse_builtin_strcmp_dev(sc_cur, cmp_v) && sc_cur.pos == e) {
                out_val = cmp_v;
                return memo_store(true, out_val, 0);
            }
            return memo_store(false, 0, 0);
        }
        // O(1) Fast-path for Linux `BUILD_BUG_ON_ZERO(e)`:
        //   6.x: `(int)(sizeof(struct { int : (-!!(e)); }))` -> 0
        //   7.x: `(int)(sizeof(struct { _Static_assert(!(e), ...); }))` -> 0
        if (dm && e - s >= 7u) {
            uint32_t ps = s, pe = e;
            if (__ldg(cur.kinds + ps) == TK_LPAREN && __ldg(cur.kinds + ps + 1) == TK_INT_KW &&
                __ldg(cur.kinds + ps + 2) == TK_RPAREN) {
                ps += 3;
                peel_outer_parens(ps, pe);
            }
            if (pe - ps >= 7u && __ldg(cur.kinds + ps) == TK_SIZEOF &&
                __ldg(cur.kinds + ps + 1) == TK_LPAREN && __ldg(dm + ps + 1) == pe - 1 &&
                __ldg(cur.kinds + ps + 2) == TK_STRUCT && __ldg(cur.kinds + ps + 3) == TK_LBRACE) {
                uint32_t rb = __ldg(dm + ps + 3);
                if (rb == pe - 2 && __ldg(cur.kinds + ps + 4) == TK_STATIC_ASSERT &&
                    is_static_assert_only_struct_dev(cur.kinds, dm, ps + 3, rb)) {
                    out_val = 0; return memo_store(true, 0, 0);
                }
                if (pe - ps >= 8u && rb == pe - 2 && __ldg(cur.kinds + ps + 4) == TK_INT_KW &&
                    __ldg(cur.kinds + ps + 5) == TK_COLON && __ldg(cur.kinds + rb - 1) == TK_SEMI) {
                    // Verify single unnamed bitfield (no other ';' inside `{ ... }`)
                    bool single_bf = true;
                    for (uint32_t q = ps + 6; q + 1 < rb; q++) {
                        uint8_t qk = __ldg(cur.kinds + q);
                        if (qk == TK_LPAREN || qk == TK_LBRACE) {
                            uint32_t m = __ldg(dm + q);
                            if (m != UINT32_MAX && m < rb) { q = m; continue; }
                        }
                        if (qk == TK_SEMI) { single_bf = false; break; }
                    }
                    if (single_bf) { out_val = 0; return memo_store(true, 0, 0); }
                }
            }
        }
        // Single O(top-level tokens) scan for `?:`, `||`, `&&` using O(1) d_match jumps!
        uint32_t compare = UINT32_MAX;
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = s; p < e; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) {
                        uint32_t m = __ldg(dm + p);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                } else if (k == TK_RPAREN) pd--;
                else if (k == TK_RBRACE) bd--;
                else if (k == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (k >= TK_LT && k <= TK_NE) compare = p;
                    if (k == TK_COMMA) return memo_store(false, 0, 0);
                    if (k == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (k == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (k == TK_LAND && first_land == UINT32_MAX) first_land = p;
                }
            }
        }
        // 1. Top-level ternary `C ? T : F` (ITERATIVE loop + try_eval_fast_const avoids 24-deep ABI recursion on Linux REQUIRED_MASK_BIT_SET!)
        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            uint32_t ts = s, te = e, tq = qpos, tc = cpos;
            for (int t_iter = 0; t_iter < 48; t_iter++) {
                int64_t cv = 0;
                int fr = try_eval_fast_const(ts, tq, cv);
                if (fr == 0) return memo_store(false, 0, 0);
                if (fr < 0 && !is_range_pure_const(ts, tq, cv, pdep + 1)) return memo_store(false, 0, 0);
                if (cv != 0) {
                    if (tq + 1 == tc) { out_val = cv; return memo_store(true, out_val, 0); }
                    ts = tq + 1; te = tc;
                } else {
                    ts = tc + 1;
                }
                peel_outer_parens(ts, te);
                tq = UINT32_MAX; tc = UINT32_MAX;
                int pd = 0, bd = 0, sd = 0, qd = 0;
                for (uint32_t p = ts; p < te; p++) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < te) { p = m; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0) {
                        if (k == TK_QUEST) { if (qd == 0 && tq == UINT32_MAX) tq = p; qd++; }
                        else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && tc == UINT32_MAX) tc = p; }
                    }
                }
                if (tq == UINT32_MAX || tc == UINT32_MAX) {
                    int fr2 = try_eval_fast_const(ts, te, out_val);
                    if (fr2 == 1) return memo_store(true, out_val, 0);
                    if (fr2 == 0) return memo_store(false, 0, 0);
                    bool ok = is_range_pure_const(ts, te, out_val, pdep + 1);
                    return memo_store(ok, out_val, 0);
                }
            }
            return memo_store(false, 0, 0);
        }
        // 2. Top-level `||` short-circuit (ITERATIVE O(N) with O(1) d_match jumps!)
        if (first_lor != UINT32_MAX) {
            uint32_t seg_s = s;
            uint32_t p = first_lor;
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0;
                if (!is_range_pure_const(seg_s, p, sv, pdep + 1)) return memo_store(false, 0, 0);
                if (sv != 0) { out_val = 1; return memo_store(true, 1, 1); }
                if (p >= e) { out_val = 0; return memo_store(true, 0, 1); }
                seg_s = p + 1;
                p = seg_s;
                while (p < e) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LOR) break;
                    p++;
                }
            }
        }
        // 3. Top-level `&&` short-circuit (ITERATIVE O(N) with O(1) d_match jumps!)
        if (first_land != UINT32_MAX) {
            uint32_t seg_s = s;
            uint32_t p = first_land;
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0;
                if (!is_range_pure_const(seg_s, p, sv, pdep + 1)) return memo_store(false, 0, 0);
                if (sv == 0) { out_val = 0; return memo_store(true, 0, 1); }
                if (p >= e) { out_val = 1; return memo_store(true, 1, 1); }
                seg_s = p + 1;
                p = seg_s;
                while (p < e) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LAND) break;
                    p++;
                }
            }
        }
        // Evaluate a parenthesized operand separately so its short-circuit
        // rules apply before the flat purity scan sees any unevaluated reads.
        // Only fold sums whose value is independent of integer promotions.
        if ((env->compile_flags & CF_AARCH64) && dm && e-s >= 5 &&
            cur.kinds[s] == TK_INT && cur.vals[s] <= INT32_MAX &&
            cur.kinds[s+1] == TK_PLUS && cur.kinds[s+2] == TK_LPAREN && dm[s+2] == e-1) {
            int64_t rhs = 0;
            if (is_range_pure_const(s+3, e-1, rhs, pdep+1) &&
                rhs >= 0 && rhs <= INT32_MAX - (int64_t)cur.vals[s]) {
                out_val = (int64_t)cur.vals[s] + rhs;
                return memo_store(true, out_val, 0);
            }
        }
        // Fast zero-ABI-call iterative Shunting-Yard evaluator (handles >95% of pure integer clauses in ~120 cycles!)
        {
            int fr = try_eval_fast_const(s, e, out_val);
            if (fr == 1) return memo_store(true, out_val, 0);
            if (fr == 0) return memo_store(false, 0, 0);
        }
        if ((env->compile_flags & CF_AARCH64) && compare != UINT32_MAX &&
            typeof_address_literal(s,compare) && typeof_address_literal(compare+1,e)) {
            TokCursor ec{cur.ts,s,e,cur.dscr};
            LocalTypedefTable lt=get_ltabs();
            ConstEval ev{ec,*env,0,&lt};
            out_val=ev.eval_cond();
            return memo_store(ec.pos==e && !ev.failed,out_val,1);
        }
        // Quick purity scan across [s, e) (fallback for sizeof / casts / __builtin_* / const-return helpers)
        uint32_t after_type_cast = UINT32_MAX;
        for (uint32_t p = s; p < e; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_STR || k == TK_FLOAT || k == TK_INC || k == TK_DEC ||
                (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_COMMA ||
                k == TK_LBRACE || k == TK_RBRACE || k == TK_ARROW || k == TK_DOT ||
                k == TK_LBRACK || k == TK_RBRACK || k == TK_GENERIC || k == TK_ASM) {
                return memo_store(false, 0, 0);
            }
            // typeof(...) in a cast examines the type without evaluating its operand
            // (e.g. Linux FIELD_GET/FIELD_PREP `typeof(_Generic(mask, ...))`).
            if (k == TK_TYPEOF && p + 1 < e && __ldg(cur.kinds + p + 1) == TK_LPAREN) {
                uint32_t m = dm ? __ldg(dm + p + 1) : UINT32_MAX;
                if (m == UINT32_MAX || m >= e) {
                    int d = 1; m = p + 2;
                    while (m < e && d > 0) {
                        if (cur.kinds[m] == TK_LPAREN) d++;
                        else if (cur.kinds[m] == TK_RPAREN) d--;
                        m++;
                    }
                    if (d != 0) return memo_store(false, 0, 0);
                    m--;
                }
                if (p > s && cur.kinds[p - 1] == TK_LPAREN && m + 1 < e && cur.kinds[m + 1] == TK_RPAREN)
                    after_type_cast = m + 2;
                p = m;
                continue;
            }
            if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OFFSETOF ||
                k == TK_BUILTIN_TYPES_COMPAT || k == TK_BUILTIN_CONSTANT_P) {
                if (p + 1 < e && __ldg(cur.kinds + p + 1) == TK_LPAREN) {
                    if (dm) {
                        uint32_t m = __ldg(dm + p + 1);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    int d = 1; p += 2;
                    while (p < e && d > 0) {
                        if (cur.kinds[p] == TK_LPAREN) d++;
                        else if (cur.kinds[p] == TK_RPAREN) d--;
                        p++;
                    }
                    p--;
                    continue;
                }
                return memo_store(false, 0, 0);
            }
            if (k == TK_BUILTIN_EXPECT && p + 1 < e && cur.kinds[p + 1] == TK_LPAREN) {
                // Allow `__builtin_expect(const_expr, 0/1)` by scanning its balanced args (allowing top-level comma inside)!
                int d = 1; uint32_t q = p + 2;
                uint32_t comma_at = UINT32_MAX;
                while (q < e && d > 0) {
                    if (cur.kinds[q] == TK_LPAREN) d++;
                    else if (cur.kinds[q] == TK_RPAREN) d--;
                    else if (cur.kinds[q] == TK_COMMA && d == 1 && comma_at == UINT32_MAX) comma_at = q;
                    q++;
                }
                if (d == 0 && comma_at != UINT32_MAX) {
                    int64_t tmp1 = 0, tmp2 = 0;
                    if (is_range_pure_const(p + 2, comma_at, tmp1, pdep + 1) &&
                        is_range_pure_const(comma_at + 1, q - 1, tmp2, pdep + 1)) {
                        p = q - 1;
                        continue;
                    }
                }
                return false;
            }
            if (k == TK_IDENT) {
                uint64_t h = cur.vals[p];
                const char* nm = cur.src + cur.offs[p];
                uint32_t nl = cur.lens[p];
                if (nl == 16u && h == decl_fnv1a_cstr("__builtin_strcmp") &&
                    p + 1 < e && cur.kinds[p + 1] == TK_LPAREN &&
                    dev_streq_cstr(nm, 16u, "__builtin_strcmp")) {
                    TokCursor sc_cur{cur.ts, p, e, cur.dscr};
                    int64_t dummy_cmp = 0;
                    if (try_parse_builtin_strcmp_dev(sc_cur, dummy_cmp)) {
                        p = sc_cur.pos - 1;
                        continue;
                    }
                    return memo_store(false, 0, 0);
                }
                int32_t li = find_local(h, nm, nl);
                if (li >= 0) {
                    if (sc->locals[li].kind == 3 || sc->locals[li].kind == 2 ||
                        (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1)) continue; // local enumval/typedef/known const
                    return false; // local variable!
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
                if (sid >= 0 && (env->syms[sid].kind == SYM_ENUMVAL || env->syms[sid].kind == SYM_TYPEDEF)) continue;
                if (sid >= 0 && env->syms[sid].kind == SYM_FUNC && env->syms[sid].is_inline_asm == 2 &&
                    p + 1 < e && cur.kinds[p + 1] == TK_LPAREN) {
                    // Constant-return `static inline` helper (e.g. `pgtable_l5_enabled()`, `folio_test_hugetlb(f)`)!
                    // Verify args have no side effects (`=`, `++`, `--`, calls)!
                    int d = 1; uint32_t q = p + 2; bool safe = true;
                    while (q < e && d > 0) {
                        uint8_t ak = cur.kinds[q];
                        if (ak == TK_INC || ak == TK_DEC || ak == TK_ASM || ak == TK_LBRACE ||
                            (ak >= TK_ASSIGN && ak <= TK_OR_ASSIGN)) { safe = false; break; }
                        if (ak == TK_IDENT && q + 1 < e && cur.kinds[q + 1] == TK_LPAREN) {
                            int32_t asid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[q], cur.src + cur.offs[q], cur.lens[q]);
                            if (asid < 0 || env->syms[asid].is_inline_asm != 2) { safe = false; break; }
                        }
                        if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                        q++;
                    }
                    if (safe && d == 0) { p = q - 1; continue; }
                }
                return false; // global variable, function, or unknown!
            }
            if (k == TK_LPAREN && p + 1 < e) {
                // Allow casts `(type)` and parenthesized expressions; disallow function calls `)(`
                if (p > s && cur.kinds[p-1] == TK_RPAREN && p != after_type_cast) {
                    // A parenthesized operand after a primitive integer or integer-typedef cast
                    // such as `(long long)(x)` or `(u64)(x)` is not an indirect call.
                    uint32_t lp = dm ? __ldg(dm + p - 1) : UINT32_MAX;
                    if (lp < s || lp >= p - 2 || cur.kinds[lp] != TK_LPAREN) return false;
                    bool has_prim = false;
                    int n_td = 0;
                    for (uint32_t q = lp + 1; q < p - 1; ++q) {
                        uint8_t t = cur.kinds[q];
                        if (t == TK_INT_KW || t == TK_SIGNED || t == TK_UNSIGNED || t == TK_LONG ||
                            t == TK_CHAR_KW || t == TK_SHORT || t == TK_BOOL) {
                            has_prim = true;
                        } else if (t == TK_CONST || t == TK_VOLATILE) {
                            continue;
                        } else if (t == TK_IDENT && n_td == 0 && !has_prim) {
                            uint64_t th = cur.vals[q];
                            const char* tn = cur.src + cur.offs[q];
                            uint32_t tl = cur.lens[q];
                            int32_t tli = find_local(th, tn, tl);
                            uint32_t ttid = UINT32_MAX;
                            if (tli >= 0) {
                                if (sc->locals[tli].kind == 2) ttid = sc->locals[tli].type_id;
                            } else {
                                int32_t tsid = tu_find_sym(*env, cur.src, env->sym_hash, th, tn, tl);
                                if (tsid >= 0 && env->syms[tsid].kind == SYM_TYPEDEF) ttid = env->syms[tsid].type_id;
                            }
                            if (ttid == UINT32_MAX || !ty_is_int(env->types[ttid])) return false;
                            n_td = 1;
                        } else {
                            return false;
                        }
                    }
                    if ((!has_prim && n_td == 0) || (has_prim && n_td > 0)) return false;
                }
            }
            // Disallow unary deref `*x` or address-of `&x` (heuristic: `*` after unary/open, `&` after unary/open)
            if ((k == TK_STAR || k == TK_AMP) && (p == s || cur.kinds[p - 1] == TK_LPAREN ||
                cur.kinds[p - 1] == TK_QUEST || cur.kinds[p - 1] == TK_COLON)) {
                // Could be pointer cast `(int*)` -> check if followed by `)` or `*`
                if (k == TK_STAR && p + 1 < e && (cur.kinds[p + 1] == TK_RPAREN || cur.kinds[p + 1] == TK_STAR ||
                    cur.kinds[p + 1] == TK_CONST || cur.kinds[p + 1] == TK_VOLATILE || cur.kinds[p + 1] == TK_RESTRICT)) {
                    continue;
                }
                return false;
            }
        }
        // Evaluate using ConstEval on [s, e) with local variable visibility for sizeof(*(ptr))!
        TokCursor ec{cur.ts, s, e, cur.dscr};
        LocalTypedefTable lt = get_ltabs();
        ConstEval ev{ec, *env, 0, &lt};
        out_val = ev.eval_cond();
        bool ok = (ec.pos == e && !ev.failed);
        return memo_store(ok, out_val, 0);
    }

    // Helper: check if token range [a, b) may have runtime side effects
    __device__ __noinline__ bool range_may_have_se(uint32_t a, uint32_t b) {
        for (uint32_t p = a; p < b; p++) {
            uint8_t k = cur.kinds[p];
            if (k == TK_INC || k == TK_DEC || k == TK_ASM || k == TK_LBRACE ||
                (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) return true;
            if (k == TK_IDENT && p + 1 < b && cur.kinds[p + 1] == TK_LPAREN) {
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[p], cur.src + cur.offs[p], cur.lens[p]);
                if (sid < 0 || (env->syms[sid].is_inline_asm != 2 && env->syms[sid].is_inline_asm != 3)) return true;
            }
        }
        return false;
    }

    // The pre-scan runs before emitting any side effects. A preceding
    // operand can store through a local's address, invalidating its initial
    // value. Let normal expression generation revisit that read in order.
    __device__ bool a64_reads_known_local(uint32_t begin, uint32_t end) {
        if (!(env->compile_flags & CF_AARCH64) || !has_any_const_local) return false;
        for (unsigned p=begin; p<end; ++p) {
            if (cur.kinds[p]!=TK_IDENT) continue;
            int li=find_local(cur.vals[p],cur.src+cur.offs[p],cur.lens[p]);
            if (li>=0 && sc->locals[li].known_kind==1) return true;
        }
        return false;
    }

    // Short-circuit constant-boolean evaluator for `if (cond)` dead-branch elimination:
    // Handles `0 && runtime()`, `runtime() && 0`, `1 || runtime()`, `runtime() || 1`,
    // `likely(0 && ...)`, `flags & 0`, `!1`, and constant-return `static inline`!
    // If `out_has_se` is non-null, sets `*out_has_se = true` when a runtime operand must still
    // be evaluated for side effects before taking the known constant branch!
    __device__ __noinline__ bool is_range_const_bool(uint32_t s, uint32_t e, int64_t& out_val, int bdep = 0, bool* out_has_se = nullptr) {
        ConstProfGuard _pg(prof);
        if (bdep > 48 || s >= e || e - s > 131072) return false;
        uint32_t orig_s = s, orig_e = e;
        if (orig_e - orig_s >= 6u) {
            const ConstMemoEntry& me = sc->const_memo[memo_idx(orig_s, orig_e)];
            if (me.epoch == const_memo_epoch && me.s == orig_s && me.e == orig_e) {
                if (me.status == 1u || me.status == 3u) { out_val = me.val; return true; }
                if (me.status == 4u) {
                    if (out_has_se) { *out_has_se = true; out_val = me.val; return true; }
                    return false;
                }
                if (me.status == 5u) return false;
                if (me.status == 6u && !out_has_se) return false;
            }
        }
        // O(1) fast path / fast reject for 1-token expressions
        if (e - s == 1) {
            uint8_t k0 = __ldg(cur.kinds + s);
            if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                    if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                    return false;
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, __ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
                return false;
            }
            return false;
        }
        // O(1) peel wrapping parentheses `( ... )` using d_match!
        peel_outer_parens(s, e);
        if (e - s == 1) {
            uint8_t k0 = __ldg(cur.kinds + s);
            if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                    if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                    return false;
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, __ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
                return false;
            }
            return false;
        }
        auto memo_bstore = [&](bool ok, int64_t v, bool has_se_flag, bool pure_bool) -> bool {
            if (orig_e - orig_s >= 6u) {
                uint32_t mi = memo_idx(orig_s, orig_e);
                const ConstMemoEntry& cur_m = sc->const_memo[mi];
                // Never downgrade an existing pure_true entry for the same range!
                if (!(cur_m.epoch == const_memo_epoch && cur_m.s == orig_s && cur_m.e == orig_e && cur_m.status == 1u)) {
                    uint8_t st = ok ? (has_se_flag ? 4u : (pure_bool ? 1u : 3u)) : (out_has_se ? 5u : 6u);
                    if (st != 0u) sc->const_memo[mi] = {orig_s, orig_e, const_memo_epoch, st, pure_bool ? (uint8_t)1u : (uint8_t)0u, 0u, v};
                }
            }
            if ((s != orig_s || e != orig_e) && e - s >= 6u) {
                uint32_t mi = memo_idx(s, e);
                const ConstMemoEntry& cur_m = sc->const_memo[mi];
                if (!(cur_m.epoch == const_memo_epoch && cur_m.s == s && cur_m.e == e && cur_m.status == 1u)) {
                    uint8_t st = ok ? (has_se_flag ? 4u : (pure_bool ? 1u : 3u)) : (out_has_se ? 5u : 6u);
                    if (st != 0u) sc->const_memo[mi] = {s, e, const_memo_epoch, st, pure_bool ? (uint8_t)1u : (uint8_t)0u, 0u, v};
                }
            }
            return ok;
        };
        const uint32_t* dm = cur.ts->d_match;
        // O(1) Fast-path for `__builtin_constant_p(arg)` (avoids full ConstEval on Linux `cpu_feature_enabled` / `static_cpu_has`!)
        if (dm && s + 3 < e && __ldg(cur.kinds + s) == TK_BUILTIN_CONSTANT_P &&
            __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
            int64_t dummy = 0;
            out_val = is_range_pure_const(s + 2, e - 1, dummy, bdep + 1) ? 1 : 0;
            return memo_bstore(true, out_val, false, true);
        }
        // Unwrap `__builtin_expect(inner, expected)` using O(1) d_match jumps!
        if (s + 3 < e && __ldg(cur.kinds + s) == TK_BUILTIN_EXPECT && __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(cur.kinds + e - 1) == TK_RPAREN) {
            if (!dm || __ldg(dm + s + 1) == e - 1) {
                uint32_t comma_at = UINT32_MAX;
                int d = 0;
                for (uint32_t p = s + 2; p < e - 1; p++) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e - 1) { p = m; continue; } }
                        d++;
                    } else if (k == TK_RPAREN || k == TK_RBRACE || k == TK_RBRACK) d--;
                    else if (k == TK_COMMA && d == 0) { comma_at = p; break; }
                }
                if (comma_at != UINT32_MAX) {
                    bool se = false;
                    bool ok = is_range_const_bool(s + 2, comma_at, out_val, bdep + 1, out_has_se ? &se : nullptr);
                    if (ok && out_has_se && se) *out_has_se = true;
                    return memo_bstore(ok, out_val, se, false);
                }
            }
        }
        // SINGLE O(top-level tokens) scan using O(1) d_match jumps over `(...)`, `{...}`, `[...]`!
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX, first_amp = UINT32_MAX;
        bool has_or_xor = false, has_bin_after_s = false, has_impure = false, has_meta_kw = false;
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = s; p < e; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (k != TK_LPAREN && pd == 0) has_impure = true;
                    if (dm) {
                        uint32_t m = __ldg(dm + p);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    continue;
                }
                if (k == TK_RPAREN) { pd--; continue; }
                if (k == TK_RBRACE) { bd--; continue; }
                if (k == TK_RBRACK) { sd--; continue; }
                if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OFFSETOF ||
                    k == TK_BUILTIN_TYPES_COMPAT || k == TK_BUILTIN_CONSTANT_P || k == TK_BUILTIN_EXPECT) {
                    has_meta_kw = true;
                } else if (k == TK_INC || k == TK_DEC || (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_ASM) {
                    has_impure = true;
                } else if (pd == 0 && (k == TK_ARROW || k == TK_DOT || k == TK_STR || k == TK_GENERIC)) {
                    has_impure = true;
                }
                if (pd == 0 && bd == 0 && sd == 0) {
                    if (k == TK_COMMA) return memo_bstore(false, 0, false, false);
                    if (k == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (k == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (k == TK_LAND && first_land == UINT32_MAX) first_land = p;
                    else if (k == TK_PIPE || k == TK_CARET) { has_or_xor = true; if (p > s) has_bin_after_s = true; }
                    else if (k == TK_AMP && p > s) {
                        uint8_t pk = __ldg(cur.kinds + p - 1);
                        if (pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_RPAREN ||
                            pk == TK_RBRACK || pk == TK_RBRACE || pk == TK_INC || pk == TK_DEC) {
                            if (first_amp == UINT32_MAX) first_amp = p;
                            has_bin_after_s = true;
                        }
                    } else if (p > s && (k == TK_EQ || k == TK_NE || k == TK_LT || k == TK_LE || k == TK_GT || k == TK_GE ||
                                         k == TK_SHL || k == TK_SHR || k == TK_PLUS || k == TK_MINUS ||
                                         k == TK_STAR || k == TK_SLASH || k == TK_PERCENT ||
                                         (k >= TK_ASSIGN && k <= TK_OR_ASSIGN))) {
                        has_bin_after_s = true;
                    }
                }
            }
        }
        // 1. Ternary `C ? T : F` (lowest precedence after comma)
        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            int64_t cv = 0; bool cse = false;
            if (is_range_const_bool(s, qpos, cv, bdep + 1, out_has_se ? &cse : nullptr)) {
                if (cse && a64_reads_known_local(qpos+1,e))
                    return memo_bstore(false, 0, false, false);
                if (cv != 0) {
                    if (qpos + 1 == cpos) { if (out_has_se && cse) *out_has_se = true; out_val = 1; return memo_bstore(true, 1, cse, false); }
                    bool tse = false;
                    if (is_range_const_bool(qpos + 1, cpos, out_val, bdep + 1, out_has_se ? &tse : nullptr)) {
                        if (out_has_se && (cse || tse)) *out_has_se = true;
                        return memo_bstore(true, out_val, cse || tse, false);
                    }
                } else {
                    bool fse = false;
                    if (is_range_const_bool(cpos + 1, e, out_val, bdep + 1, out_has_se ? &fse : nullptr)) {
                        if (out_has_se && (cse || fse)) *out_has_se = true;
                        return memo_bstore(true, out_val, cse || fse, false);
                    }
                }
            }
            return memo_bstore(false, 0, false, false);
        }
        // 2. Logical OR `||` (ITERATIVE O(N) with O(1) d_match jumps!)
        if (first_lor != UINT32_MAX) {
            uint32_t seg_s = s, p = first_lor;
            bool all_const = true, any_se = false;
            bool is_kern = is_kernel_model();
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0; bool sse = false;
                if (any_se && a64_reads_known_local(seg_s,p))
                    return memo_bstore(false, 0, false, false);
                bool try_seg = all_const || is_kern || (p - seg_s <= 4u);
                if (try_seg && is_range_const_bool(seg_s, p, sv, bdep + 1, out_has_se ? &sse : nullptr)) {
                    if (sse) any_se = true;
                    if (sv != 0) {
                        if (all_const || out_has_se || !any_se) {
                            if (out_has_se && any_se) *out_has_se = true;
                            out_val = 1;
                            return memo_bstore(true, 1, any_se, all_const && !any_se);
                        }
                        return memo_bstore(false, 0, false, false);
                    }
                } else {
                    all_const = false;
                    if (!any_se && range_may_have_se(seg_s, p)) any_se = true;
                    if (any_se && !out_has_se) return memo_bstore(false, 0, false, false);
                }
                if (p >= e) {
                    if (all_const) {
                        if (out_has_se && any_se) *out_has_se = true;
                        out_val = 0;
                        return memo_bstore(true, 0, any_se, !any_se);
                    }
                    return memo_bstore(false, 0, false, false);
                }
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LOR) break;
                    p++;
                }
            }
        }
        // 3. Logical AND `&&` (ITERATIVE O(N) with O(1) d_match jumps!)
        if (first_land != UINT32_MAX) {
            uint32_t seg_s = s, p = first_land;
            bool all_const = true, any_se = false;
            bool is_kern = is_kernel_model();
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0; bool sse = false;
                if (any_se && a64_reads_known_local(seg_s,p))
                    return memo_bstore(false, 0, false, false);
                bool try_seg = all_const || is_kern || (p - seg_s <= 4u);
                if (try_seg && is_range_const_bool(seg_s, p, sv, bdep + 1, out_has_se ? &sse : nullptr)) {
                    if (sse) any_se = true;
                    if (sv == 0) {
                        if (all_const || out_has_se || !any_se) {
                            if (out_has_se && any_se) *out_has_se = true;
                            out_val = 0;
                            return memo_bstore(true, 0, any_se, all_const && !any_se);
                        }
                        return memo_bstore(false, 0, false, false);
                    }
                } else {
                    all_const = false;
                    if (!any_se && range_may_have_se(seg_s, p)) any_se = true;
                    if (any_se && !out_has_se) return memo_bstore(false, 0, false, false);
                }
                if (p >= e) {
                    if (all_const) {
                        if (out_has_se && any_se) *out_has_se = true;
                        out_val = 1;
                        return memo_bstore(true, 1, any_se, !any_se);
                    }
                    return memo_bstore(false, 0, false, false);
                }
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LAND) break;
                    p++;
                }
            }
        }
        // 4. Bitwise `& 0` (only when no lower-precedence `|` or `^`)
        if (first_amp != UINT32_MAX && !has_or_xor) {
            int pd = 0, bd = 0, sd = 0;
            for (uint32_t p = first_amp; p < e; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m; continue; } }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                } else if (k == TK_RPAREN) pd--;
                else if (k == TK_RBRACE) bd--;
                else if (k == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && k == TK_AMP && p > s) {
                    uint8_t pk = __ldg(cur.kinds + p - 1);
                    if (pk != TK_IDENT && pk != TK_INT && pk != TK_CHAR && pk != TK_RPAREN &&
                        pk != TK_RBRACK && pk != TK_RBRACE && pk != TK_INC && pk != TK_DEC) continue;
                    // Evaluate the two sides independently. A conditional
                    // can contain a runtime value on its unselected arm.
                    int64_t lhs = 0, rhs = 0;
                    bool rc = is_range_pure_const(p + 1, e, rhs);
                    bool lc = is_range_pure_const(s, p, lhs);
                    if (lc && rc && (uint64_t)lhs <= 0x7fffffff && (uint64_t)rhs <= 0x7fffffff) {
                        out_val = lhs & rhs;
                        return memo_bstore(true, out_val, false, true);
                    }
                    if (rc && rhs == 0) {
                        bool lhs_se = range_may_have_se(s, p);
                        if (!lhs_se || out_has_se) { if (out_has_se && lhs_se) *out_has_se = true; out_val = 0; return memo_bstore(true, 0, lhs_se, false); }
                    }
                    if (lc && lhs == 0) {
                        bool rhs_se = range_may_have_se(p + 1, e);
                        if (!rhs_se || out_has_se) { if (out_has_se && rhs_se) *out_has_se = true; out_val = 0; return memo_bstore(true, 0, rhs_se, false); }
                    }
                }
            }
        }
        // 5. Unary `!expr` (only when NO top-level binary operator splits the expression)
        if (s + 1 < e && __ldg(cur.kinds + s) == TK_BANG && !has_bin_after_s) {
            int64_t iv = 0; bool ise = false;
            if (is_range_const_bool(s + 1, e, iv, bdep + 1, out_has_se ? &ise : nullptr)) {
                if (out_has_se && ise) *out_has_se = true;
                out_val = (iv == 0) ? 1 : 0;
                return memo_bstore(true, out_val, ise, false);
            }
        }
        // Fast reject: if an impure token (`->`, `.`, `[`, `{`, `=`, `++`, etc.) was seen at top level and no `sizeof`/`__builtin_*` wraps it!
        if (has_impure && !has_meta_kw) return memo_bstore(false, 0, false, false);
        if (!has_impure && !has_meta_kw) {
            int fr = try_eval_fast_const(s, e, out_val);
            if (fr == 1) return memo_bstore(true, out_val, false, true);
            if (fr == 0) return memo_bstore(false, 0, false, false);
        }
        bool ok = is_range_pure_const(s, e, out_val);
        if (!ok) return memo_bstore(false, 0, false, false);
        return true;
    }

    // Check if a dead-branch token range contains a C statement label (`ident:`) that a `goto` might target
    // (e.g. Linux 6.12 `scoped_guard`: `if (0) { __UNIQUE_ID_label: break; } else { ... }`)!
    __device__ __noinline__ bool range_has_label(uint32_t s, uint32_t e) const {
        int pd = 0;
        for (uint32_t p = s; p + 1 < e; p++) {
            uint8_t k = cur.kinds[p];
            if (k == TK_LPAREN) pd++;
            else if (k == TK_RPAREN) { if (pd > 0) pd--; }
            else if (pd == 0 && k == TK_IDENT && cur.kinds[p + 1] == TK_COLON) {
                if (p == s) return true;
                uint8_t prev = cur.kinds[p - 1];
                if (prev == TK_LBRACE || prev == TK_SEMI || prev == TK_RBRACE ||
                    prev == TK_COLON || prev == TK_RPAREN || prev == TK_ELSE) {
                    return true;
                }
            }
        }
        return false;
    }

    // Skip one balanced C statement (for dead-branch elimination on constant `if (0)` / `if (1)`)!
    __device__ __noinline__ void skip_dead_stmt(int depth = 0) {
        if (depth > 128 || cur.pos >= cur.end) {
            if (depth>128 && (env->compile_flags & CF_AARCH64)) err_code=-115;
            return;
        }
        uint8_t k = cur.kind();
        if (k == TK_SEMI) { cur.pos++; return; }
        if (k == TK_LBRACE) { cur.skip_balanced(TK_LBRACE, TK_RBRACE); return; }
        if (k == TK_IF) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            skip_dead_stmt(depth + 1);
            if (cur.match(TK_ELSE)) skip_dead_stmt(depth + 1);
            return;
        }
        if (k == TK_WHILE || k == TK_FOR || k == TK_SWITCH) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            skip_dead_stmt(depth + 1);
            return;
        }
        if (k == TK_DO) {
            cur.pos++; skip_dead_stmt(depth + 1);
            if (cur.match(TK_WHILE)) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            cur.match(TK_SEMI);
            return;
        }
        if ((k == TK_IDENT && cur.kind(1) == TK_COLON) || k == TK_DEFAULT) {
            cur.pos += (k == TK_DEFAULT) ? 1 : 2;
            if (k == TK_DEFAULT) cur.match(TK_COLON);
            skip_dead_stmt(depth + 1);
            return;
        }
        if (k == TK_CASE) {
            cur.pos++;
            while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                else cur.pos++;
            }
            cur.match(TK_COLON);
            skip_dead_stmt(depth + 1);
            return;
        }
        // Simple statement: scan to matching ';' at paren/brace/bracket depth 0
        while (cur.pos < cur.end) {
            uint8_t tk = cur.kind();
            if (tk == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            else if (tk == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
            else if (tk == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
            else if (tk == TK_SEMI) { cur.pos++; break; }
            else if (tk == TK_RBRACE) break;
            else cur.pos++;
        }
    }

    // Skip one balanced expression up to stop token (`,` or `)` or `:`) at depth 0
    __device__ __noinline__ void skip_dead_expr(uint8_t stop1, uint8_t stop2 = TK_EOF) {
        while (cur.pos < cur.end) {
            uint8_t tk = cur.kind();
            if (tk == stop1 || tk == stop2) break;
            if (tk == TK_RPAREN || tk == TK_RBRACE || tk == TK_RBRACK || tk == TK_SEMI) break;
            if (tk == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            else if (tk == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
            else if (tk == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
            else if (tk == TK_QUEST && stop1 == TK_COLON) {
                // Skip nested ternary `? ... :`
                cur.pos++;
                skip_dead_expr(TK_COLON, TK_EOF);
                cur.match(TK_COLON);
            } else cur.pos++;
        }
    }

    // The default AArch64 guard is a data object supplied by the runtime.
    __device__ __noinline__ int32_t stack_guard_symbol() {
        const char* name = "__stack_chk_guard";
        constexpr unsigned len = sizeof("__stack_chk_guard") - 1;
        uint64_t hash = fnv1a_hash(name, len);
        int32_t id = tu_find_sym(*env, cur.src, env->sym_hash, hash, name, len);
        if (id >= 0) return id;
        unsigned off = tu_alloc_synth(*env, len+1);
        if (off == UINT32_MAX) return -1;
        for (unsigned i=0; i<=len; ++i) env->synth_names[off+i] = name[i];
        SymRec sr{};
        sr.name_hash = hash; sr.name_off = off | 0x80000000u; sr.name_len = len;
        sr.kind = SYM_VAR; sr.type_id = TID_U64; sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
        return tu_add_sym(*env, env->sym_hash, sr);
    }

    // Find or synthesize an extern function symbol by C-string name (for __builtin_memcpy etc.)
    __device__ __noinline__ int32_t find_or_add_extern_func(const char* cname, uint32_t clen, uint32_t ret_t) {
        uint64_t h = fnv1a_hash(cname, clen);
        int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, cname, clen);
        if (sid >= 0) return sid;
        uint32_t soff = tu_alloc_synth(*env, clen + 1);
        if (soff == UINT32_MAX) return -1;
        for (uint32_t i = 0; i < clen; i++) env->synth_names[soff + i] = cname[i];
        env->synth_names[soff + clen] = '\0';
        TypeRec ft{};
        ft.kind = TY_FUNC; ft.is_complete = 1; ft.size = 8; ft.align = 8; ft.base = ret_t;
        uint32_t ftid = tu_alloc_type(*env, ft);
        SymRec sr{};
        sr.name_hash = h; sr.name_off = soff | 0x80000000u; sr.name_len = clen;
        sr.type_id = ftid; sr.kind = SYM_FUNC; sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
        return tu_add_sym(*env, env->sym_hash, sr);
    }

    // ---- Load / Store helpers ----
    // Load scalar of type `tid` from address in `base_reg + disp` into RAX (int/ptr) or XMM0 (float/double)
    __device__ __noinline__ void emit_load_slow(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0) {
        const TypeRec& t = env->types[tid];
        if (t.kind == TY_F80 && (env->compile_flags & CF_AARCH64)) err_code = -101;
        switch (t.kind) {
            case TY_BOOL:
            case TY_U8:   if (seg) a.set_next_seg(seg); a.movzx_rm8(RAX, base_reg, disp); break;
            case TY_I8:   if (seg) a.set_next_seg(seg); a.movsx_rm8(RAX, base_reg, disp); break;
            case TY_U16:  if (seg) a.set_next_seg(seg); a.movzx_rm16(RAX, base_reg, disp); break;
            case TY_I16:  if (seg) a.set_next_seg(seg); a.movsx_rm16(RAX, base_reg, disp); break;
            case TY_ENUM:
                if (seg) a.set_next_seg(seg);
                if (t.size == 1) { if (t.is_unsigned) a.movzx_rm8(RAX, base_reg, disp); else a.movsx_rm8(RAX, base_reg, disp); }
                else if (t.size == 2) { if (t.is_unsigned) a.movzx_rm16(RAX, base_reg, disp); else a.movsx_rm16(RAX, base_reg, disp); }
                else if (t.size == 8) { a.mov_rm64(RAX, base_reg, disp); }
                else { if (t.is_unsigned) a.mov_rm32(RAX, base_reg, disp); else a.movsxd_rm(RAX, base_reg, disp); }
                break;
#ifdef GPUCC_ARCH_D_ONLY
            case TY_FP16: case TY_F16: a.load_h(XMM0,base_reg,disp); break;
#endif
            case TY_F32:  a.movss_xm(XMM0, base_reg, disp); break;
            case TY_F64:
            case TY_F80:  a.movsd_xm(XMM0, base_reg, disp); break;
            default:
                // Aggregate / array: leave address in RAX!
                if (base_reg != RAX || disp != 0) a.lea(RAX, base_reg, disp, t.size ? t.size : 8);
                break;
        }
    }
#ifdef GPUCC_ARCH_D_ONLY
    __device__ static bool a64_atomic_scalar(const TypeRec& t) {
        return (ty_is_int(t) || t.kind==TY_PTR) && (t.size==1 || t.size==2 || t.size==4 || t.size==8);
    }

    // Direct lvalue conversions and assignments to _Atomic objects are seq_cst.
    __device__ __noinline__ void emit_atomic_access(uint32_t tid, bool store, uint8_t base, int32_t disp) {
        const TypeRec& t=env->types[tid];
        if (!a64_atomic_scalar(t)) {
            err_code=-102;
            return;
        }
        uint8_t addr=store ? RCX : RAX;
        if (base!=addr || disp) a.lea(addr,base,disp,t.size);
        a.asm_barrier();
        a.a64_atomic(store,t.size,false);
        a.asm_barrier();
        if (!store && !t.is_unsigned && t.kind!=TY_PTR) emit_cast(TID_U64,tid);
    }
#endif

    __device__ __forceinline__ void emit_load(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0) {
#ifdef GPUCC_ARCH_D_ONLY
        if (env->types[tid].is_atomic) return emit_atomic_access(tid,false,base_reg,disp);
#endif
        uint8_t tk = env->types[tid].kind;
        if (tk == TY_I64 || tk == TY_U64 || tk == TY_PTR) { if (seg) a.set_next_seg(seg); a.mov_rm64(RAX, base_reg, disp); return; }
        if (tk == TY_I32) { if (seg) a.set_next_seg(seg); a.movsxd_rm(RAX, base_reg, disp); return; }
        if (tk == TY_U32) { if (seg) a.set_next_seg(seg); a.mov_rm32(RAX, base_reg, disp); return; }
        emit_load_slow(tid, base_reg, disp, seg);
    }

    // Store RAX (or XMM0) of type `tid` into [base_reg + disp]
    // For aggregates: RAX holds src address -> memcpy `t.size` bytes to [base_reg + disp]!
    __device__ __noinline__ void emit_store_slow(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0) {
        const TypeRec& t = env->types[tid];
        if (t.kind == TY_F80 && (env->compile_flags & CF_AARCH64)) err_code = -101;
        switch (t.kind) {
            case TY_BOOL:
                a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX);
                if (seg) a.set_next_seg(seg);
                a.mov_mr8(base_reg, disp, RAX); break;
            case TY_I8: case TY_U8:   if (seg) a.set_next_seg(seg); a.mov_mr8(base_reg, disp, RAX); break;
            case TY_I16: case TY_U16: if (seg) a.set_next_seg(seg); a.mov_mr16(base_reg, disp, RAX); break;
            case TY_ENUM:
                if (seg) a.set_next_seg(seg);
                if (t.size == 1) a.mov_mr8(base_reg, disp, RAX);
                else if (t.size == 2) a.mov_mr16(base_reg, disp, RAX);
                else if (t.size == 8) a.mov_mr64(base_reg, disp, RAX);
                else a.mov_mr32(base_reg, disp, RAX);
                break;
#ifdef GPUCC_ARCH_D_ONLY
            case TY_FP16: case TY_F16: a.store_h(base_reg,disp,XMM0); break;
#endif
            case TY_F32: a.movss_mx(base_reg, disp, XMM0); break;
            case TY_F64: case TY_F80: a.movsd_mx(base_reg, disp, XMM0); break;
            case TY_STRUCT: case TY_UNION: case TY_I128: case TY_U128:
                if (t.size > 0) {
                    a.push(RDI); a.push(RSI); a.push(RCX);
                    a.mov_rr64(RSI, RAX);
                    a.lea(RDI, base_reg, disp, t.size ? t.size : 8);
                    a.mov_ri64(RCX, t.size);
                    a.rep_movsb();
                    a.pop(RCX); a.pop(RSI); a.pop(RDI);
                }
                break;
            default: break;
        }
    }
    __device__ __forceinline__ void emit_store(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0) {
#ifdef GPUCC_ARCH_D_ONLY
        if (env->types[tid].is_atomic) return emit_atomic_access(tid,true,base_reg,disp);
#endif
        uint8_t tk = env->types[tid].kind;
        if (tk == TY_I64 || tk == TY_U64 || tk == TY_PTR) { if (seg) a.set_next_seg(seg); a.mov_mr64(base_reg, disp, RAX); return; }
        if (tk == TY_I32 || tk == TY_U32) { if (seg) a.set_next_seg(seg); a.mov_mr32(base_reg, disp, RAX); return; }
        emit_store_slow(tid, base_reg, disp, seg);
    }

    // Extract bitfield after loading storage unit into RAX
    __device__ __noinline__ void emit_bitfield_extract(uint32_t tid, uint8_t bit_off, uint8_t bit_width) {
        if (bit_width == 0 || bit_width >= 64) return;
        const TypeRec& t = env->types[tid];
        if (t.is_unsigned || t.kind == TY_BOOL) {
            if (bit_off > 0) a.shr_i64(RAX, bit_off);
            uint64_t mask = (1ULL << bit_width) - 1ULL;
            a.mov_ri64(RCX, mask);
            a.and_rr64(RAX, RCX);
        } else {
            uint8_t shl_amt = (uint8_t)(64 - (bit_off + bit_width));
            uint8_t shr_amt = (uint8_t)(64 - bit_width);
            if (shl_amt > 0) a.shl_i64(RAX, shl_amt);
            if (shr_amt > 0) a.sar_i64(RAX, shr_amt);
        }
    }

    // Store RAX into bitfield at [dst_reg] (uses R11 for dst addr; clobbers RCX, RDX, R10, R11)
    __device__ __noinline__ void emit_bitfield_store(uint32_t tid, uint8_t dst_reg, uint8_t bit_off, uint8_t bit_width, uint8_t seg = 0) {
        a.mov_rr64(R11, dst_reg);     // preserve dst address in R11!
        uint64_t mask = (bit_width >= 64) ? ~0ULL : ((1ULL << bit_width) - 1ULL);
        a.mov_ri64(RCX, mask);
        a.and_rr64(RAX, RCX);         // val & mask
        a.mov_rr64(R10, RAX);         // save masked value
        if (bit_off > 0) a.shl_i64(R10, bit_off);
        // Load existing storage unit into RDX
        a.push(RAX);
        emit_load(tid, R11, 0, seg);
        a.mov_rr64(RDX, RAX);
        a.pop(RAX);
        uint64_t clear_mask = ~(mask << bit_off);
        a.mov_ri64(RCX, clear_mask);
        a.and_rr64(RDX, RCX);
        a.or_rr64(RDX, R10);
        a.push(RAX);
        a.mov_rr64(RAX, RDX);
        uint32_t raw_tid = (env->types[tid].kind == TY_BOOL) ? TID_U8 : tid;
        emit_store(raw_tid, R11, 0, seg);
        a.pop(RAX);
        // Sign-extend return value if signed bitfield
        if (!env->types[tid].is_unsigned && env->types[tid].kind != TY_BOOL && bit_width < 64) {
            uint8_t sh = (uint8_t)(64 - bit_width);
            a.shl_i64(RAX, sh);
            a.sar_i64(RAX, sh);
        }
    }

    // Type conversion: convert value currently in RAX / XMM0 from `from_tid` to `to_tid`
    // Keep diagnostics at assignment-like conversions. Explicit C casts
    // and compiler-generated representation changes go through emit_cast.
    // Function pointer casts allow pointer substitutions, equally wide
    // integers, and the generic void (*)(void) callback type.
    __device__ __noinline__ bool incompatible_callback(unsigned from, unsigned to) {
        const TypeRec& src=env->types[from];
        const TypeRec& dst=env->types[to];
        if (src.kind!=TY_PTR || dst.kind!=TY_PTR || src.base==dst.base) return false;
        const TypeRec& f=env->types[src.base];
        const TypeRec& t=env->types[dst.base];
        if (f.kind!=TY_FUNC || t.kind!=TY_FUNC ||
            (!f.members_count && f.base==TID_VOID) || (!t.members_count && t.base==TID_VOID)) return false;
        if (f.members_count!=t.members_count && !(f.is_variadic || t.is_variadic)) return true;
        unsigned n=f.members_count<t.members_count ? f.members_count : t.members_count;
        if (f.members_start>env->max_params || n>env->max_params-f.members_start ||
            t.members_start>env->max_params || n>env->max_params-t.members_start) return false;
        for (unsigned i=0; i<=n; ++i) {
            unsigned a=i ? env->params[f.members_start+i-1].type_id : f.base;
            unsigned b=i ? env->params[t.members_start+i-1].type_id : t.base;
            if (a==b) continue;
            const TypeRec& x=env->types[a];
            const TypeRec& y=env->types[b];
            if (x.kind==TY_PTR && y.kind==TY_PTR) continue;
            if (ty_is_int(x) && ty_is_int(y) && x.size==y.size) continue;
            if (x.kind!=y.kind || x.kind==TY_STRUCT || x.kind==TY_UNION) return true;
        }
        return false;
    }

    __device__ __noinline__ void check_conversion(unsigned from, unsigned to) {
        const TypeRec& f = env->types[from];
        const TypeRec& t = env->types[to];
        if (env->compile_flags & CF_ERR_INT_CONVERSION) {
            if (f.kind==TY_PTR && ty_is_int(t) && t.kind!=TY_BOOL) err_code=-111;
            if (t.kind==TY_PTR && ty_is_int(f)) {
                int64_t value=0;
                if (!a.pos || !a.try_get_single_imm(a.pos-1,value) || value!=0)
                    err_code=-111;
            }
        }
        if (f.kind==TY_ENUM && t.kind==TY_ENUM && from!=to)
            warnings |= env->warnings.enabled & AW_ENUM_CONVERSION;
        if (f.kind!=TY_PTR || t.kind!=TY_PTR) return;
        bool check_types = env->compile_flags & CF_ERR_POINTER_TYPES;
        if (!check_types && !(env->warnings.enabled & AW_POINTER_SIGN)) return;
        unsigned x=f.base, y=t.base;
        if (env->types[x].kind==TY_VOID || env->types[y].kind==TY_VOID) return;
        for (unsigned i=0; x!=y && i<16; ++i) {
            const TypeRec& l=env->types[x];
            const TypeRec& r=env->types[y];
            if (l.kind==TY_PTR && r.kind==TY_PTR) {
                x=l.base;
                y=r.base;
                continue;
            }
            // GCC treats a signedness-only difference as -Wpointer-sign.
            if (i==0 && ty_is_int(l) && ty_is_int(r) && l.size==r.size &&
                l.kind!=TY_BOOL && r.kind!=TY_BOOL) {
                if (l.is_unsigned!=r.is_unsigned && l.kind!=TY_ENUM && r.kind!=TY_ENUM)
                    warnings |= env->warnings.enabled & AW_POINTER_SIGN;
                return;
            }
            if (!check_types) return;
            if (l.kind!=r.kind || ((l.kind==TY_STRUCT || l.kind==TY_UNION) &&
                                   l.is_complete && r.is_complete && l.members_start!=r.members_start))
                err_code=-112;
            return;
        }
    }
    __device__ __forceinline__ void implicit_cast(unsigned from, unsigned to) {
        if (from!=to && ((env->compile_flags & (CF_ERR_INT_CONVERSION | CF_ERR_POINTER_TYPES)) ||
                         (env->warnings.enabled & (AW_ENUM_CONVERSION | AW_POINTER_SIGN))))
            check_conversion(from,to);
        emit_cast(from,to);
    }

    __device__ __forceinline__ void emit_cast(uint32_t from_tid, uint32_t to_tid) {
        if (from_tid == to_tid) return;
        uint8_t tk = env->types[to_tid].kind;
        if (tk == TY_VOID) return;
        if (tk == TY_I64 || tk == TY_U64 || tk == TY_PTR) {
            uint8_t fk = env->types[from_tid].kind;
            if ((fk >= TY_BOOL && fk <= TY_U64) || fk == TY_PTR || fk == TY_ENUM) return;
        }
        emit_cast_slow(from_tid, to_tid);
    }
    __device__ __noinline__ void emit_cast_slow(uint32_t from_tid, uint32_t to_tid) {
        if (from_tid == to_tid) return;
        const TypeRec& f = env->types[from_tid];
        const TypeRec& t = env->types[to_tid];
        if (t.kind == TY_VOID) return;
        if ((f.kind == TY_F80 || t.kind == TY_F80) && (env->compile_flags & CF_AARCH64)) err_code = -101;
        bool f128 = (f.kind == TY_I128 || f.kind == TY_U128);
        bool t128 = (t.kind == TY_I128 || t.kind == TY_U128);
        if (f128 && t128) return;
        if ((env->compile_flags & CF_AARCH64) &&
            ((f128 && ty_is_float(t)) || (t128 && ty_is_float(f)))) {
            err_code=-101;
            return;
        }
        if (t128 && !f128) {
            emit_cast(from_tid, (t.kind == TY_U128) ? TID_U64 : TID_I64);
            int32_t s = alloc_stack(16, 16);
            a.mov_mr64(RBP, s, RAX);
            if ((env->compile_flags & CF_AARCH64) ? f.is_unsigned : t.kind == TY_U128) { a.xor_rr32(RCX, RCX); a.mov_mr64(RBP, s + 8, RCX); }
            else { a.cqo(); a.mov_mr64(RBP, s + 8, RDX); }
            a.lea(RAX, RBP, s, 16);
            return;
        }
        if (f128 && !t128) {
            if (t.kind == TY_BOOL) {
                a.mov_rm64(RCX, RAX, 8);
                a.mov_rm64(RAX, RAX, 0);
                a.or_rr64(RAX, RCX);
                a.test_rr64(RAX, RAX);
                a.setcc(CC_NE, RAX);
                return;
            }
            a.mov_rm64(RAX, RAX, 0);
            emit_cast(TID_U64, to_tid);
            return;
        }
        if (ty_is_agg(t) || t.kind == TY_ARRAY) return;

#ifdef GPUCC_ARCH_D_ONLY
        // The low 16 bits of v0 hold the storage representation, including
        // for assignment results. Copies must not quiet signaling NaNs.
        if (ty_is_half(f)) {
            if (ty_is_half(t)) return;
            if (t.kind==TY_F64) a.a64_fp(A64Fp::HalfToDouble,false);
            else if (t.kind==TY_F32 || ty_is_int(t)) {
                a.fcvt_sh();
                if (ty_is_int(t)) emit_cast(TID_F32,to_tid);
            } else err_code=-101;
            return;
        }
        if (ty_is_half(t)) {
            // Every integer within the finite binary16 range is exact in
            // binary32. A double, however, must round directly to half.
            if (ty_is_int(f)) emit_cast(from_tid,TID_F32);
            else if (f.kind!=TY_F32 && f.kind!=TY_F64) { err_code=-101; return; }
            a.a64_fp(A64Fp::ToHalf,f.kind!=TY_F64);
            return;
        }
#endif
        bool ff = ty_is_float(f);
        bool tf = ty_is_float(t);

        if (t.kind == TY_BOOL) {
            if (ff) {
                a.pxor_xx(XMM1, XMM1);
                if (f.kind == TY_F32) a.ucomiss(XMM0, XMM1);
                else a.ucomisd(XMM0, XMM1);
                a.setcc(CC_NE, RAX);
                // NaN is truthy (PF=1)
                a.setcc(CC_P, RCX);
                a.or_rr64(RAX, RCX);
            } else {
                a.test_rr64(RAX, RAX);
                a.setcc(CC_NE, RAX);
            }
            return;
        }

        if (!ff && !tf) {
            // Integer/Ptr -> Integer/Ptr
            switch (t.kind) {
                case TY_I8:  a.movsx_rr8(RAX, RAX); break;
                case TY_U8:  a.movzx_rr8(RAX, RAX); break;
                case TY_I16: a.movsx_rr16(RAX, RAX); break;
                case TY_U16: a.movzx_rr16(RAX, RAX); break;
                case TY_I32:
                    if (t.is_unsigned) a.mov_rr32(RAX, RAX);
                    else a.movsxd_rr(RAX, RAX);
                    break;
                case TY_ENUM:
                    if (t.size == 1) { if (t.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
                    else if (t.size == 2) { if (t.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
                    else if (t.size == 8) { /* already 64-bit */ }
                    else { if (t.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
                    break;
                case TY_U32: a.mov_rr32(RAX, RAX); break;
                case TY_I64: case TY_U64: case TY_PTR:
                    // Values in RAX are already properly sign/zero extended when loaded/computed!
                    break;
                default: break;
            }
            return;
        }

#ifdef GPUCC_ARCH_D_ONLY
        // Use the actual integer width and signedness. In particular, an
        // unsigned 64-bit conversion needs neither a branch nor a signed
        // intermediate on AArch64. Narrow integer results remain extended.
        if (env->compile_flags & CF_AARCH64) {
            if (ty_is_int(f) && tf) {
                a.a64_fp(f.is_unsigned ? A64Fp::FromUnsigned : A64Fp::FromSigned,
                         t.kind==TY_F32, f.size==8);
                return;
            }
            if (ff && ty_is_int(t)) {
                a.a64_fp(t.is_unsigned ? A64Fp::ToUnsigned : A64Fp::ToSigned,
                         f.kind==TY_F32, t.size==8);
                if (t.size<4 || (t.size==4 && !t.is_unsigned)) emit_cast(TID_I64,to_tid);
                return;
            }
        }
#endif

        if (!ff && tf) {
            // Integer -> Float/Double
            if (f.kind == TY_U64) {
                // Unsigned 64-bit -> double/float (handle high bit >= 2^63!)
                a.test_rr64(RAX, RAX);
                uint32_t j_neg = a.jcc_rel32(CC_S);
                if (t.kind == TY_F32) a.cvtsi2ss64(XMM0, RAX);
                else a.cvtsi2sd64(XMM0, RAX);
                uint32_t j_done = a.jmp_rel32();
                a.patch_branch(j_neg, a.pos);
                a.mov_rr64(RCX, RAX);
                a.shr_i64(RAX, 1);
                a.and_ri64(RCX, 1);
                a.or_rr64(RAX, RCX);
                if (t.kind == TY_F32) { a.cvtsi2ss64(XMM0, RAX); a.addss(XMM0, XMM0); }
                else { a.cvtsi2sd64(XMM0, RAX); a.addsd(XMM0, XMM0); }
                a.patch_branch(j_done, a.pos);
            } else {
                if (t.kind == TY_F32) a.cvtsi2ss64(XMM0, RAX);
                else a.cvtsi2sd64(XMM0, RAX);
            }
            return;
        }

        if (ff && !tf) {
            // Float/Double -> Integer
            if (t.kind == TY_U64) {
                // Handle values >= 2^63 cleanly
                if (f.kind == TY_F32) { a.cvtss2sd(XMM0, XMM0); }
                // 2^63 as double = 0x43E0000000000000ULL
                a.mov_ri64(RCX, 0x43E0000000000000ULL);
                a.movq_xr(XMM1, RCX);
                a.ucomisd(XMM0, XMM1);
                uint32_t j_big = a.jcc_rel32(CC_AE);
                a.cvttsd2si64(RAX, XMM0);
                uint32_t j_end = a.jmp_rel32();
                a.patch_branch(j_big, a.pos);
                a.subsd(XMM0, XMM1);
                a.cvttsd2si64(RAX, XMM0);
                a.mov_ri64(RCX, 0x8000000000000000ULL);
                a.xor_rr64(RAX, RCX);
                a.patch_branch(j_end, a.pos);
            } else {
                if (f.kind == TY_F32) a.cvttss2si64(RAX, XMM0);
                else a.cvttsd2si64(RAX, XMM0);
                emit_cast(TID_I64, to_tid);
            }
            return;
        }

        // Float <-> Double
        if (f.kind == TY_F32 && (t.kind == TY_F64 || t.kind == TY_F80)) a.cvtss2sd(XMM0, XMM0);
        else if ((f.kind == TY_F64 || f.kind == TY_F80) && t.kind == TY_F32) a.cvtsd2ss(XMM0, XMM0);
    }

    // Emit test against 0 and jump if zero (or non-zero)
    __device__ __noinline__ uint32_t emit_branch_cond_slow(uint32_t tid, bool jump_if_zero) {
        if (ty_is_half(env->types[tid])) { emit_cast(tid,TID_F32); tid=TID_F32; }
        if (ty_is_float(env->types[tid])) {
            a.pxor_xx(XMM1, XMM1);
            if (env->types[tid].kind == TY_F32) a.ucomiss(XMM0, XMM1);
            else a.ucomisd(XMM0, XMM1);
            // Note: NaN sets PF=1, ZF=1! For C99, NaN is truthy (non-zero).
            if (jump_if_zero) {
                uint32_t j_nan = a.jcc_rel32(CC_P); // NaN -> do NOT jump (fall through to true!)
                uint32_t j_z   = a.jcc_rel32(CC_E);
                a.patch_branch(j_nan, a.pos);
                return j_z;
            } else {
                // jump if non-zero (NE or P)
                a.setcc(CC_NE, RAX);
                a.setcc(CC_P, RCX);
                a.or_rr64(RAX, RCX);
                a.test_rr64(RAX, RAX);
                return a.jcc_rel32(CC_NE);
            }
        }
        if (env->types[tid].kind == TY_I128 || env->types[tid].kind == TY_U128) {
            a.mov_rm64(RCX, RAX, 8);
            a.mov_rm64(RAX, RAX, 0);
            a.or_rr64(RAX, RCX);
        }
        a.test_rr64(RAX, RAX);
        return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
    }
    __device__ __forceinline__ uint32_t emit_branch_cond(uint32_t tid, bool jump_if_zero) {
        const TypeRec& t = env->types[tid];
        if (!ty_is_float(t) && t.kind != TY_I128 && t.kind != TY_U128) {
            a.test_rr64(RAX, RAX);
            return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
        }
        return emit_branch_cond_slow(tid, jump_if_zero);
    }

    // Emit symbol address into `dst_reg` (PIE-safe GOTPCREL for userspace, direct PC32 under -mcmodel=kernel/-fno-PIE!)
    __device__ __noinline__ void emit_sym_addr(uint8_t dst_reg, uint32_t sid) {
        const SymRec& s = env->syms[sid];
        if (is_kernel_model()) {
            // -mcmodel=kernel: sign-extended 32-bit absolute virtual address (`movq $sym, %dst`, R_X86_64_32S)!
            // Required by early boot (.head.text __startup_64) where RIP is physical while _text/_end are virtual!
            a.mov_sym_32s(dst_reg, sid);
        } else if ((env->compile_flags & CF_A64_PIC) && s.linkage != LINK_STATIC &&
                   (s.elf_visibility == 1 || (!s.elf_visibility &&
                    (!s.is_defined || !(env->compile_flags & CF_VIS_HIDDEN))))) {
            // A default-visibility definition in a shared library is preemptible.
            a.mov_rip_got(dst_reg, sid);
        } else if (s.linkage == LINK_STATIC || (s.is_defined && s.section != SEC_UNDEF)) {
            // Local/defined symbol in this TU -> direct RIP-relative LEA (R_X86_64_PC32)!
            a.lea_rip_reloc(dst_reg, sid, 0, REL_SYM);
        } else {
            // External symbol (e.g., stdout, errno, malloc, external globals) -> PIE-safe GOT load!
            a.mov_rip_got(dst_reg, sid);
        }
    }

    // Emit double/float constant into XMM0 via immediate register transfer (zero .rodata bloat!)
    __device__ __noinline__ void emit_float_imm(uint64_t dbl_bits, bool is_f32) {
        if (is_f32) {
            double dv; memcpy(&dv, &dbl_bits, 8);
            float fv = (float)dv;
            uint32_t fb; memcpy(&fb, &fv, 4);
            a.mov_ri32(RAX, fb);
            a.movd_xr(XMM0, RAX);
        } else {
            a.mov_ri64(RAX, dbl_bits);
            a.movq_xr(XMM0, RAX);
        }
    }

    // Helper: detect if [es, ee) is a direct global symbol reference (+ optional struct fields / array index / const offset!)
    __device__ __noinline__ bool try_extract_global_sym_expr(
        uint32_t es, uint32_t ee, bool allow_deref, uint32_t& out_sid, int64_t& out_add)
    {
        uint32_t p = es, e = ee;
        out_add = 0;
        if (p >= e) return false;

        // Peel trailing `[const_idx]` or `+ const` / `- const` BEFORE peeling outer parens/casts!
        // Handles `&((const char *)boot_cpu_data.x86_capability)[bit >> 3]` cleanly!
        bool had_outer_amp = false;
        while (p < e && cur.kinds[p] == TK_LPAREN && e > p + 1 && cur.kinds[e - 1] == TK_RPAREN) {
            int d = 0; bool encloses = true;
            for (uint32_t k = p; k < e - 1; k++) {
                if (cur.kinds[k] == TK_LPAREN) d++;
                else if (cur.kinds[k] == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
            }
            if (encloses) { p++; e--; } else break;
        }
        if (p < e && cur.kinds[p] == TK_AMP) { had_outer_amp = true; p++; }

        // &(&object[.field|[idx]]*)->member[.field|[idx]]* is the address of a
        // nested member of a direct global/local-static object (e.g. Linux
        // static_branch_unlikely(&__UNIQUE_ID_ddebug.key.dd_key_false) ->
        // &(&__UNIQUE_ID_ddebug.key.dd_key_false)->key), without a pointer load.
        if ((env->compile_flags & CF_AARCH64) && had_outer_amp && p + 4 < e &&
            cur.kinds[p] == TK_LPAREN && cur.kinds[p + 1] == TK_AMP) {
            int pd = 1;
            uint32_t rp = p + 1;
            while (rp < e && pd > 0) {
                if (cur.kinds[rp] == TK_LPAREN) pd++;
                else if (cur.kinds[rp] == TK_RPAREN) pd--;
                if (pd > 0) rp++;
            }
            if (pd == 0 && rp + 2 < e && cur.kinds[rp + 1] == TK_ARROW && cur.kinds[rp + 2] == TK_IDENT &&
                p + 2 < rp) {
                // Unwrap balanced parens around `(__tracepoint_foo).key` or `((__tracepoint_foo).key)`
                uint32_t base_s = p + 2, base_e = rp;
                while (base_s + 1 < base_e && cur.kinds[base_s] == TK_LPAREN && cur.kinds[base_e - 1] == TK_RPAREN) {
                    int cd = 0; bool wraps = true;
                    for (uint32_t t = base_s; t < base_e - 1; ++t) {
                        if (cur.kinds[t] == TK_LPAREN) cd++;
                        else if (cur.kinds[t] == TK_RPAREN && --cd == 0) { wraps = false; break; }
                    }
                    if (!wraps) break;
                    base_s++; base_e--;
                }
                unsigned id = base_s;
                uint32_t q = base_s + 1;
                if (cur.kinds[base_s] == TK_LPAREN) {
                    int ipd = 1;
                    uint32_t irp = base_s + 1;
                    while (irp < base_e && ipd > 0) {
                        if (cur.kinds[irp] == TK_LPAREN) ipd++;
                        else if (cur.kinds[irp] == TK_RPAREN) ipd--;
                        if (ipd > 0) irp++;
                    }
                    if (ipd == 0 && irp < base_e) {
                        uint32_t is = base_s + 1, ie = irp;
                        while (is + 1 < ie && cur.kinds[is] == TK_LPAREN && cur.kinds[ie - 1] == TK_RPAREN) {
                            int cd = 0; bool wraps = true;
                            for (uint32_t t = is; t < ie - 1; ++t) {
                                if (cur.kinds[t] == TK_LPAREN) cd++;
                                else if (cur.kinds[t] == TK_RPAREN && --cd == 0) { wraps = false; break; }
                            }
                            if (!wraps) break;
                            is++; ie--;
                        }
                        if (ie == is + 1 && cur.kinds[is] == TK_IDENT) {
                            id = is;
                            q = irp + 1;
                        }
                    }
                }
                if (cur.kinds[id] != TK_IDENT) return false;
                const char* name = cur.src + cur.offs[id];
                int li = find_local(cur.vals[id], name, cur.lens[id]);
                int sid = -1;
                int64_t add = 0;
                bool is_ptr_base = false;
                uint32_t ctid = UINT32_MAX;
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 2) {
                        sid = sc->locals[li].known_sym_id;
                        add = sc->locals[li].enum_val;
                        ctid = sc->locals[li].type_id;
                        is_ptr_base = true;
                    } else if (sc->locals[li].kind == 1 || sc->locals[li].kind == 5) {
                        sid = sc->locals[li].rbp_off;
                    } else {
                        return false;
                    }
                } else {
                    sid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[id], name, cur.lens[id]);
                }
                if (sid < 0 || env->syms[sid].kind != SYM_VAR || env->syms[sid].is_tls) return false;
                if (!is_ptr_base) ctid = env->syms[sid].type_id;
                auto walk_direct_chain = [&](uint32_t& q, uint32_t limit) -> bool {
                    while (q < limit) {
                        if (is_ptr_base) {
                            if (cur.kinds[q] == TK_ARROW && q + 1 < limit && cur.kinds[q + 1] == TK_IDENT &&
                                ctid < env->num_types && env->types[ctid].kind == TY_PTR) {
                                uint32_t ptid = env->types[ctid].base;
                                if (ptid >= env->num_types) return false;
                                FieldRec f{}; unsigned extra = 0;
                                if (!tu_find_field(*env, cur.src, ptid, cur.vals[q + 1],
                                                   cur.src + cur.offs[q + 1], cur.lens[q + 1], f, extra) || f.bit_width)
                                    return false;
                                add += (int64_t)(extra + f.offset);
                                ctid = f.type_id;
                                is_ptr_base = false;
                                q += 2;
                                continue;
                            }
                            if (cur.kinds[q] == TK_LBRACK && ctid < env->num_types &&
                                env->types[ctid].kind == TY_PTR) {
                                uint32_t rb = q + 1; int bd = 1;
                                while (rb < limit && bd > 0) {
                                    if (cur.kinds[rb] == TK_LBRACK) bd++;
                                    else if (cur.kinds[rb] == TK_RBRACK) bd--;
                                    rb++;
                                }
                                int64_t bidx = 0;
                                if (bd != 0 || !is_range_pure_const(q + 1, rb - 1, bidx) || bidx < 0) return false;
                                uint32_t etid = env->types[ctid].base;
                                if (etid >= env->num_types || env->types[etid].size == 0u) return false;
                                uint32_t esz = env->types[etid].size;
                                if (bidx > INT32_MAX / (int64_t)esz) return false;
                                add += bidx * (int64_t)esz;
                                ctid = etid;
                                is_ptr_base = false;
                                q = rb;
                                continue;
                            }
                            return false;
                        }
                        if (cur.kinds[q] == TK_DOT && q + 1 < limit && cur.kinds[q + 1] == TK_IDENT) {
                            FieldRec f{}; unsigned extra = 0;
                            if (!tu_find_field(*env, cur.src, ctid, cur.vals[q + 1],
                                               cur.src + cur.offs[q + 1], cur.lens[q + 1], f, extra) || f.bit_width)
                                return false;
                            add += (int64_t)(extra + f.offset);
                            ctid = f.type_id;
                            q += 2;
                        } else if (cur.kinds[q] == TK_LBRACK && ctid < env->num_types &&
                                   env->types[ctid].kind == TY_ARRAY) {
                            uint32_t rb = q + 1; int bd = 1;
                            while (rb < limit && bd > 0) {
                                if (cur.kinds[rb] == TK_LBRACK) bd++;
                                else if (cur.kinds[rb] == TK_RBRACK) bd--;
                                rb++;
                            }
                            int64_t bidx = 0;
                            if (bd != 0 || !is_range_pure_const(q + 1, rb - 1, bidx) || bidx < 0) return false;
                            uint32_t etid = env->types[ctid].base;
                            if (etid >= env->num_types || env->types[etid].size == 0u) return false;
                            uint32_t esz = env->types[etid].size;
                            if (bidx > INT32_MAX / (int64_t)esz) return false;
                            add += bidx * (int64_t)esz;
                            ctid = etid;
                            q = rb;
                        } else {
                            return false;
                        }
                    }
                    return q == limit;
                };
                if (!walk_direct_chain(q, base_e) || is_ptr_base) return false;
                FieldRec f{}; unsigned extra = 0;
                if (!tu_find_field(*env, cur.src, ctid, cur.vals[rp + 2],
                                   cur.src + cur.offs[rp + 2], cur.lens[rp + 2], f, extra) || f.bit_width)
                    return false;
                add += (int64_t)(extra + f.offset);
                ctid = f.type_id;
                q = rp + 3;
                if (!walk_direct_chain(q, e)) return false;
                out_sid = (uint32_t)sid;
                out_add = add;
                return true;
            }
        }

        // Check trailing `[const_expr]` at end of [p, e)
        int64_t trail_brack_idx = 0;
        bool has_trail_brack = false;
        if (had_outer_amp && e > p + 2 && cur.kinds[e - 1] == TK_RBRACK) {
            int bd = 1;
            uint32_t lb = e - 2;
            while (lb > p && bd > 0) {
                if (cur.kinds[lb] == TK_RBRACK) bd++;
                else if (cur.kinds[lb] == TK_LBRACK) { bd--; if (bd == 0) break; }
                lb--;
            }
            if (bd == 0 && cur.kinds[lb] == TK_LBRACK && is_range_pure_const(lb + 1, e - 1, trail_brack_idx)) {
                has_trail_brack = true;
                e = lb;
            }
        }

        // Peel leading parens, `*`, `&`, and type casts `(const char *)`
        const bool a64 = (env->compile_flags & CF_AARCH64) != 0;
        uint32_t cast_elem_sz = 0;
        bool paren_after_cast = false;
        unsigned star_cnt = 0;
        unsigned amp_cnt = had_outer_amp ? 1u : 0u;
        bool stripped = true;
        while (stripped && p < e) {
            stripped = false;
            while (p < e && cur.kinds[p] == TK_LPAREN && e > p + 1 && cur.kinds[e - 1] == TK_RPAREN) {
                int d = 0; bool encloses = true;
                for (uint32_t k = p; k < e - 1; k++) {
                    if (cur.kinds[k] == TK_LPAREN) d++;
                    else if (cur.kinds[k] == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
                }
                if (encloses) {
                    if (cast_elem_sz != 0u) paren_after_cast = true;
                    p++; e--; stripped = true;
                } else break;
            }
            if ((allow_deref || had_outer_amp) && p < e && cur.kinds[p] == TK_STAR) { p++; star_cnt++; stripped = true; continue; }
            if (p < e && cur.kinds[p] == TK_AMP) {
                if (a64 && star_cnt > 0u) return false;
                had_outer_amp = true; amp_cnt++; p++; stripped = true; continue;
            }
            if (p < e && cur.kinds[p] == TK_LPAREN) {
                TokCursor pr{cur.ts, p + 1, e, cur.dscr};
                LocalTypedefTable lt = get_ltabs();
                if (is_type_start(pr, *env, &lt)) {
                    uint32_t ctid = parse_type_name(pr, *env, 0, &lt);
                    if (pr.match(TK_RPAREN) && pr.pos < e) {
                        if (a64 && env->types[ctid].kind != TY_PTR) return false;
                        if (cast_elem_sz == 0 && env->types[ctid].kind == TY_PTR) {
                            cast_elem_sz = env->types[env->types[ctid].base].size;
                            if (cast_elem_sz == 0) cast_elem_sz = 1;
                        }
                        p = pr.pos;
                        stripped = true;
                        continue;
                    }
                }
            }
        }

        // Allow parenthesized base identifier before `.`/`[`/`+`/`-`, e.g. `&(__tracepoint_foo).key`.
        uint32_t base_id_pos = p;
        uint32_t base_next_pos = p + 1;
        if (p < e && cur.kinds[p] == TK_LPAREN) {
            int ipd = 1;
            uint32_t irp = p + 1;
            while (irp < e && ipd > 0) {
                if (cur.kinds[irp] == TK_LPAREN) ipd++;
                else if (cur.kinds[irp] == TK_RPAREN) ipd--;
                if (ipd > 0) irp++;
            }
            if (ipd == 0 && irp + 1 < e &&
                (cur.kinds[irp + 1] == TK_DOT || cur.kinds[irp + 1] == TK_ARROW ||
                 cur.kinds[irp + 1] == TK_LBRACK ||
                 cur.kinds[irp + 1] == TK_PLUS || cur.kinds[irp + 1] == TK_MINUS)) {
                uint32_t is = p + 1, ie = irp;
                while (is + 1 < ie && cur.kinds[is] == TK_LPAREN && cur.kinds[ie - 1] == TK_RPAREN) {
                    int cd = 0; bool wraps = true;
                    for (uint32_t t = is; t < ie - 1; ++t) {
                        if (cur.kinds[t] == TK_LPAREN) cd++;
                        else if (cur.kinds[t] == TK_RPAREN && --cd == 0) { wraps = false; break; }
                    }
                    if (!wraps) break;
                    is++; ie--;
                }
                if (ie == is + 1 && cur.kinds[is] == TK_IDENT) {
                    base_id_pos = is;
                    base_next_pos = irp + 1;
                }
            }
        }

        if (base_id_pos < e && cur.kinds[base_id_pos] == TK_IDENT) {
            uint64_t h = cur.vals[base_id_pos];
            const char* nm = cur.src + cur.offs[base_id_pos];
            uint32_t nl = cur.lens[base_id_pos];
            int32_t li = find_local(h, nm, nl);
            int32_t sid = -1;
            bool from_known_ptr = false;
            uint32_t known_ptr_tid = UINT32_MAX;
            if (li >= 0) {
                if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 2) {
                    // Known compile-time global symbol + offset (e.g. inlined param or local ptr init)!
                    sid = sc->locals[li].known_sym_id;
                    out_add += sc->locals[li].enum_val;
                    from_known_ptr = true;
                    known_ptr_tid = sc->locals[li].type_id;
                } else if (sc->locals[li].kind == 1 || sc->locals[li].kind == 5) {
                    sid = sc->locals[li].rbp_off;
                } else {
                    return false;
                }
            } else {
                sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
            }
            if (sid >= 0 && (env->syms[sid].kind == SYM_VAR || env->syms[sid].kind == SYM_FUNC)) {
                if (a64 && env->syms[sid].is_tls) return false;
                uint32_t ctid = from_known_ptr ? known_ptr_tid : env->syms[sid].type_id;
                bool is_ptr_rval = from_known_ptr;
                p = base_next_pos;
                // Follow `.field`, `->field` (on a known compile-time pointer), and `[const_idx]`!
                while (p < e) {
                    if (cur.kinds[p] == TK_ARROW && p + 1 < e && cur.kinds[p + 1] == TK_IDENT) {
                        if (!is_ptr_rval || ctid >= env->num_types || env->types[ctid].kind != TY_PTR) return false;
                        uint32_t ptid = env->types[ctid].base;
                        if (ptid >= env->num_types) return false;
                        FieldRec f{}; uint32_t ex = 0;
                        if (!tu_find_field(*env, cur.src, ptid, cur.vals[p + 1], cur.src + cur.offs[p + 1], cur.lens[p + 1], f, ex))
                            return false;
                        if (a64 && f.bit_width) return false;
                        out_add += (int64_t)(f.offset + ex);
                        ctid = f.type_id;
                        is_ptr_rval = false;
                        p += 2;
                    } else if (cur.kinds[p] == TK_DOT && p + 1 < e && cur.kinds[p + 1] == TK_IDENT) {
                        if (a64 && is_ptr_rval) return false;
                        FieldRec f{}; uint32_t ex = 0;
                        if (tu_find_field(*env, cur.src, ctid, cur.vals[p + 1], cur.src + cur.offs[p + 1], cur.lens[p + 1], f, ex)) {
                            if (a64 && f.bit_width) return false;
                            out_add += (int64_t)(f.offset + ex);
                            ctid = f.type_id;
                        } else if (a64) {
                            return false;
                        }
                        p += 2;
                    } else if (cur.kinds[p] == TK_LBRACK) {
                        if (a64) {
                            if (ctid >= env->num_types) return false;
                            uint8_t tk = env->types[ctid].kind;
                            if (tk == TY_PTR) {
                                if (!is_ptr_rval) return false; // indexing a non-known-ptr requires a runtime load
                                is_ptr_rval = false;            // one deref transitions known ptr rvalue -> lvalue
                            } else if (tk != TY_ARRAY) {
                                return false;
                            }
                        }
                        uint32_t rb = p + 1; int bd = 1;
                        while (rb < e && bd > 0) { if (cur.kinds[rb] == TK_LBRACK) bd++; else if (cur.kinds[rb] == TK_RBRACK) bd--; rb++; }
                        int64_t bidx = 0;
                        if (bd == 0 && is_range_pure_const(p + 1, rb - 1, bidx)) {
                            uint32_t bt = (env->types[ctid].kind == TY_ARRAY || env->types[ctid].kind == TY_PTR) ? env->types[ctid].base : UINT32_MAX;
                            if (a64 && (bt >= env->num_types || env->types[bt].size == 0u)) return false;
                            uint32_t esz = (bt != UINT32_MAX) ? env->types[bt].size : 1u;
                            if (bt != UINT32_MAX) ctid = bt;
                            out_add += bidx * (int64_t)(esz ? esz : 1);
                            p = rb;
                        } else return false;
                    } else break;
                }
                if (a64) {
                    if (amp_cnt > 1u) return false;
                    unsigned outer_derefs = star_cnt + (has_trail_brack ? 1u : 0u);
                    if (env->syms[sid].kind == SYM_FUNC && outer_derefs > 0u) return false;
                    if (is_ptr_rval) {
                        if (outer_derefs > 1u) return false;
                        if (outer_derefs == 0u && (had_outer_amp || allow_deref)) return false;
                        if (outer_derefs == 1u) {
                            // One deref (`*p` or `p[i]`) transitions known pointer rvalue -> lvalue
                            // (only valid as an address if balanced by outer `&` or `allow_deref`).
                            if (ctid < env->num_types && env->types[ctid].kind == TY_PTR &&
                                !cast_elem_sz) {
                                uint32_t bt = env->types[ctid].base;
                                if (bt >= env->num_types) return false;
                            }
                            is_ptr_rval = false;
                        }
                    } else if (outer_derefs > 0u) {
                        // A non-known-ptr lvalue can only be dereferenced at compile time
                        // if it is a direct array (never a TY_PTR, which needs a runtime load).
                        if (outer_derefs > 1u || ctid >= env->num_types || env->types[ctid].kind != TY_ARRAY)
                            return false;
                    }
                }
                if (has_trail_brack) {
                    uint32_t esz = cast_elem_sz ? cast_elem_sz :
                                   ((env->types[ctid].kind == TY_ARRAY || env->types[ctid].kind == TY_PTR) ? env->types[env->types[ctid].base].size : 1);
                    out_add += trail_brack_idx * (int64_t)(esz ? esz : 1);
                }
                bool ok_addr = allow_deref || had_outer_amp || (a64 ? is_ptr_rval : from_known_ptr) ||
                               env->syms[sid].kind == SYM_FUNC ||
                               (ctid < env->max_types && env->types[ctid].kind == TY_ARRAY);
                if (!ok_addr) return false;
                if (p == e) { out_sid = (uint32_t)sid; return true; }
                if (p + 1 < e && (cur.kinds[p] == TK_PLUS || cur.kinds[p] == TK_MINUS)) {
                    if (a64) {
                        // Reject cast peeled across parens around inner pointer arithmetic: `(char *)(p + 1)`.
                        if (paren_after_cast) return false;
                        // Reject lower-precedence top-level operators in `[p + 1, e)` (e.g. `p + 1 == 0`,
                        // `p + 1 ? a : b`, `p + 1 && 1`), and `x - a + b` after `TK_MINUS`.
                        int pd = 0, bd = 0;
                        for (uint32_t k = p + 1; k < e; k++) {
                            uint8_t kk = cur.kinds[k];
                            if (kk == TK_LPAREN) pd++;
                            else if (kk == TK_RPAREN) pd--;
                            else if (kk == TK_LBRACK) bd++;
                            else if (kk == TK_RBRACK) bd--;
                            else if (pd == 0 && bd == 0) {
                                if (kk == TK_AMP || (kk >= TK_SHL && kk <= TK_COMMA)) return false;
                                if (cur.kinds[p] == TK_MINUS && (kk == TK_PLUS || kk == TK_MINUS)) return false;
                            }
                        }
                    }
                    int64_t delta = 0;
                    if (is_range_pure_const(p + 1, e, delta)) {
                        int64_t step = 1;
                        if (a64) {
                            if (had_outer_amp) {
                                if (star_cnt || has_trail_brack || cast_elem_sz) return false;
                                if (ctid >= env->num_types || env->types[ctid].size == 0u) return false;
                                step = (int64_t)env->types[ctid].size;
                            } else if (cast_elem_sz) {
                                step = (int64_t)cast_elem_sz;
                            } else if (ctid < env->num_types && (env->types[ctid].kind == TY_PTR || env->types[ctid].kind == TY_ARRAY)) {
                                uint32_t bt = env->types[ctid].base;
                                uint32_t bsz = (bt < env->num_types) ? env->types[bt].size : 0u;
                                if (!bsz) return false;
                                step = (int64_t)bsz;
                            } else {
                                return false;
                            }
                        }
                        out_sid = (uint32_t)sid;
                        out_add += ((cur.kinds[p] == TK_MINUS) ? -delta : delta) * step;
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // Outlined cold inliner for `is_inline_asm == 1` & `is_inline_asm == 4` (keeps gen_call tiny & low-stack!)
    __device__ __noinline__ bool try_gen_call_inline(int32_t direct_sym, int depth, ExprVal& out_val) {
        if constexpr (ENABLE_INLINE_ASM) {
            uint32_t hbs_raw = env->syms[direct_sym].body_start & 0x7FFFFFFFu;
            const TokenStreamSoA* hts = (env->syms[direct_sym].body_start & 0x80000000u)
                                        ? pch_ts : (wave_ts ? wave_ts : cur.ts);
            if (env->syms[direct_sym].type_id < env->max_types &&
                hts && hbs_raw < env->syms[direct_sym].body_end &&
                env->syms[direct_sym].body_end < hts->total_tokens) {
                const SymRec& hs = env->syms[direct_sym];
                const TypeRec& hft = env->types[hs.type_id];
                uint32_t nparams = (hft.kind == TY_FUNC) ? hft.members_count : 0;
                if (nparams > 16 || hft.is_variadic) return false;
                uint32_t arg_s[16], arg_e[16];
                int nargs = 0;
                uint32_t save_call_pos = cur.pos;
                cur.match(TK_LPAREN);
                while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) {
                    uint32_t as = cur.pos;
                    int pd = 0, bd = 0;
                    while (cur.pos < cur.end) {
                        uint8_t tk = cur.kind();
                        if (tk == TK_LPAREN) pd++;
                        else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                        else if (tk == TK_LBRACE) bd++;
                        else if (tk == TK_RBRACE) { if (bd > 0) bd--; }
                        else if (tk == TK_COMMA && pd == 0 && bd == 0) break;
                        cur.pos++;
                    }
                    if (nargs == 16) { cur.pos = save_call_pos; return false; }
                    arg_s[nargs] = as; arg_e[nargs] = cur.pos; nargs++;
                    if (!cur.match(TK_COMMA)) break;
                }
                cur.match(TK_RPAREN);

                // For `is_inline_asm == 4`, ONLY inline at depth 0 if an argument ACTUALLY tested in `if(...)`
                // (`if_param_mask` stored in `hs.val`) is a known compile-time constant!
                bool do_inline = (hs.is_inline_asm == 1);
                bool callee_in_pch = (hs.body_start & 0x80000000u) != 0;
                uint32_t bs_raw = hs.body_start & 0x7FFFFFFFu;
                uint32_t callee_toks = (hs.body_end > bs_raw) ? (hs.body_end - bs_raw) : 0u;
                uint32_t need_ir = callee_toks * 6u + 384u;
                if (!do_inline && hs.is_inline_asm == 4 && inline_depth == 0 && nargs <= 16 &&
                    a.pos + need_ir < a.cap) {
                    uint32_t pmask = (hs.val != 0) ? (uint32_t)hs.val : 0xFFu;
                    for (uint32_t i = 0; i < nparams && (int)i < nargs && i < 16; i++) {
                        if (i < 8u && !(pmask & (1u << i))) continue;
                        int64_t dummy_cv = 0;
                        if (arg_s[i] < arg_e[i] && is_range_const_bool(arg_s[i], arg_e[i], dummy_cv)) {
                            do_inline = true;
                            break;
                        }
                    }
                }
                if (!do_inline) {
                    cur.pos = save_call_pos;
                    return false;
                }
                uint64_t pt_inl0 = (prof && inline_depth == 0) ? clock64() : 0ULL;
                if (prof) {
                    if (hs.is_inline_asm == 1) prof->cnt_inl1++;
                    else prof->cnt_inl4++;
                    prof->toks_inl += callee_toks;
                }
                uint8_t  pknown[16];
                int32_t  pksym[16];
                int64_t  pcval[16];
                int32_t  pslot[16];
                uint32_t ptids[16];
                TokCursor saved_caller = cur;
                for (uint32_t i = 0; i < nparams && i < 16 && (hft.members_start + i) < env->max_params; i++) {
                    const FuncParamRec& pr = env->params[hft.members_start + i];
                    ptids[i] = pr.type_id;
                    const TypeRec& pt = env->types[pr.type_id];
                    pslot[i] = alloc_stack(pt.size ? pt.size : 8, pt.align ? pt.align : 8);
                    pknown[i] = 0; pksym[i] = -1; pcval[i] = 0;
                    if ((int)i < nargs && arg_s[i] < arg_e[i]) {
                        int64_t cv = 0;
                        uint32_t gsid = 0; int64_t gadd = 0;
                        if (!ty_is_agg(pt) && !ty_is_half(pt) && is_range_const_bool(arg_s[i], arg_e[i], cv)) {
                            // Propagate the parameter's converted value, including
                            // when a wider caller constant wraps on assignment.
                            if ((env->compile_flags & CF_AARCH64) && ty_is_int(pt)) {
                                if (pt.kind == TY_BOOL) cv = cv != 0;
                                else if (pt.size && pt.size < 8) {
                                    unsigned shift = 64u - 8u * pt.size;
                                    uint64_t high = (uint64_t)cv << shift;
                                    cv = pt.is_unsigned ? (int64_t)(high >> shift) : (int64_t)high >> shift;
                                }
                            }
                            a.mov_ri64(RAX, (uint64_t)cv);
                            emit_store(pr.type_id, RBP, pslot[i]);
                            pknown[i] = 1;
                            pcval[i] = cv;
                        } else if (!ty_is_agg(pt) && !ty_is_half(pt) && try_extract_global_sym_expr(arg_s[i], arg_e[i], false, gsid, gadd)) {
                            emit_sym_addr(RAX, gsid);
                            if (gadd != 0) a.add_ri64(RAX, (int32_t)gadd);
                            emit_store(pr.type_id, RBP, pslot[i]);
                            pknown[i] = 2;
                            pksym[i] = (int32_t)gsid;
                            pcval[i] = gadd;
                        } else {
                            cur.pos = arg_s[i]; cur.end = arg_e[i];
                            ExprVal av = gen_assign(depth + 1);
                            uint32_t dt = ty_decay(*env, av.type_id);
                            if (!ty_is_agg(pt) || a64_wide_int(*env,pt)) emit_cast(dt, pr.type_id);
                            emit_store(pr.type_id, RBP, pslot[i]);
                        }
                    }
                }

                push_scope();
                for (uint32_t i = 0; i < nparams && i < 16 && (hft.members_start + i) < env->max_params; i++) {
                    const FuncParamRec& pr = env->params[hft.members_start + i];
                    if (pr.name_len > 0) {
                        add_local(pr.name_hash, pr.name_off, pr.name_len, ptids[i], pslot[i], 0, pcval[i], pknown[i], pksym[i]);
                    }
                }
                uint32_t saved_ret_tid = ret_tid;
                uint32_t saved_ret_base = num_rets;
                uint32_t saved_fn_lbase = fn_local_base;
                uint32_t saved_inline_id = cur_inline_id;
                int32_t  saved_sret = sret_rbp_off;
                bool     saved_term = stmt_terminated;
                ret_tid = hft.base;
                fn_local_base = num_locals;
                cur_inline_id = ++inline_seq;
                sret_rbp_off = 0;
                const TypeRec& inl_rt = env->types[hft.base];
                bool inl_is_agg = (ty_is_agg(inl_rt) && inl_rt.size > 0);
                int32_t inl_ret_slot = 0;
                SysvClass inl_rc{};
                if (inl_is_agg) {
                    inl_ret_slot = alloc_stack(inl_rt.size, inl_rt.align);
                    inl_rc = classify_sysv_agg(*env, hft.base);
                    if (inl_rc.n_eightbytes == 0 && !a64_simd_count(*env, inl_rt)) {
                        int32_t sret_ptr_slot = alloc_stack(8, 8);
                        a.lea(RAX, RBP, inl_ret_slot, inl_rt.size);
                        a.mov_mr64(RBP, sret_ptr_slot, RAX);
                        sret_rbp_off = sret_ptr_slot;
                    }
                }
                bool trace_error = inline_trace && !err_code;
                inline_depth++;

                if (callee_in_pch && pch_ts) {
                    cur = TokCursor{pch_ts, bs_raw, hs.body_end + 1, cur.dscr};
                } else if (!callee_in_pch && wave_ts) {
                    cur = TokCursor{wave_ts, bs_raw, hs.body_end + 1, cur.dscr};
                } else {
                    cur.pos = bs_raw;
                    cur.end = hs.body_end + 1;
                }
                const_memo_epoch++;
                const_local_gen++;
                gen_stmt(depth + 1);
                const_memo_epoch++;
                const_local_gen++;

                if (trace_error && err_code && inline_depth<=8) {
                    inline_trace->symbols[inline_depth-1] = (uint16_t)direct_sym;
                    if (inline_trace->depth < inline_depth)
                        inline_trace->depth = (uint8_t)inline_depth;
                }
                inline_depth--;
                uint32_t inline_end = a.pos;
                for (uint32_t ri = saved_ret_base; ri < num_rets; ri++) {
                    a.patch_branch(sc->ret_patches[ri], inline_end);
                }
                if (inl_is_agg) {
#ifdef GPUCC_ARCH_D_ONLY
                    if (unsigned nq = a64_simd_count(*env, inl_rt)) {
                        a.lea(R10, RBP, inl_ret_slot, inl_rt.size);
                        a.a64_simd_mem(true, 0, nq, inl_rt.size);
                    } else
#endif
                    if (inl_rc.n_eightbytes > 0) {
                        int gp_r = 0, fp_r = 0;
                        if (inl_rc.lo == SYSV_INT) { a.mov_mr64(RBP, inl_ret_slot, gp_r == 0 ? RAX : second_result_reg()); gp_r++; }
                        else if (inl_rc.lo == SYSV_SSE) { a.movsd_mx(RBP, inl_ret_slot, (uint8_t)fp_r++); }
                        if (inl_rc.n_eightbytes == 2) {
                            if (inl_rc.hi == SYSV_INT) { a.mov_mr64(RBP, inl_ret_slot + 8, gp_r == 0 ? RAX : second_result_reg()); gp_r++; }
                            else if (inl_rc.hi == SYSV_SSE) { a.movsd_mx(RBP, inl_ret_slot + 8, (uint8_t)fp_r++); }
                        }
                    }
                    a.lea(RAX, RBP, inl_ret_slot, inl_rt.size);
                }
                num_rets = saved_ret_base;
                ret_tid = saved_ret_tid;
                fn_local_base = saved_fn_lbase;
                cur_inline_id = saved_inline_id;
                sret_rbp_off = saved_sret;
                stmt_terminated = saved_term;
                pop_scope(false, !inl_is_agg);
                cur = saved_caller;
                if (prof && inline_depth == 0) prof->clk_inline += (clock64() - pt_inl0);
                out_val = {hft.base, false, 0, 0};
                return true;
            }
        }
        return false;
    }

#ifdef GPUCC_ARCH_D_ONLY
    // GNU fpclassify takes five integer result expressions followed by
    // the floating operand. Evaluate the operand once, then execute just
    // the selected expression. Comparing magnitudes as unsigned integers
    // preserves subnormal and signaling-NaN classification.
    __device__ __noinline__ ExprVal gen_fpclassify(int depth) {
        cur.pos += 2;
        uint32_t start[5], branch[4], done[4];
        for (int i=0; i<5; ++i) {
            start[i] = cur.pos;
            skip_dead_expr(TK_COMMA, TK_RPAREN);
            if (!cur.match(TK_COMMA)) { err_code=-102; return {TID_I32,false,0,0}; }
        }
        ExprVal value = gen_assign(depth+1);
        unsigned kind = env->types[value.type_id].kind;
        if (!cur.match(TK_RPAREN) || (kind!=TY_F32 && kind!=TY_F64)) {
            err_code=-102;
            return {TID_I32,false,0,0};
        }
        uint32_t end = cur.pos;
        bool single = kind==TY_F32;
        if (single) a.movd_rx(RAX,XMM0);
        else a.movq_rx(RAX,XMM0);
        a.shl_i64(RAX,single ? 33 : 1);
        a.mov_ri64(R11,single ? 0xff00000000000000ULL : 0xffe0000000000000ULL);
        a.cmp_rr64(RAX,R11);
        branch[0]=a.jcc_rel32(CC_A); // NaN
        a.cmp_rr64(RAX,R11);
        branch[1]=a.jcc_rel32(CC_E); // infinity
        a.mov_ri64(R11,1ULL << (single ? 56 : 53));
        a.cmp_rr64(RAX,R11);
        branch[2]=a.jcc_rel32(CC_AE); // normal
        a.cmp_ri64(RAX,0);
        branch[3]=a.jcc_rel32(CC_NE); // subnormal
        for (int i=4; i>=0; --i) {
            if (i<4) a.patch_branch(branch[i],a.pos);
            cur.pos=start[i];
            ExprVal result=gen_assign(depth+1);
            if (!cur.match(TK_COMMA) || !ty_is_int(env->types[result.type_id])) err_code=-102;
            emit_cast(result.type_id,TID_I32);
            if (i) done[i-1]=a.jmp_rel32();
        }
        for (unsigned i=0; i<4; ++i) a.patch_branch(done[i],a.pos);
        cur.pos=end;
        return {TID_I32,false,0,0};
    }

    __device__ a64_memory::Kind a64_memory_library(int32_t id, const TypeRec& ft) const {
        using namespace a64_memory;
        uint64_t flags = env->compile_flags;
        if (!(flags & CF_AARCH64) || !(flags & CF_A64_OPT) ||
            (flags & (CF_FREESTANDING | CF_NO_BUILTIN)) || id<0 || (unsigned)id>=env->num_syms ||
            ft.kind!=TY_FUNC || ft.is_variadic || ft.members_count!=3 || ft.base!=TID_VOIDPTR)
            return None;
        const SymRec& fn = env->syms[id];
        bool fill = fn.name_hash==decl_fnv1a_cstr("memset");
        bool move = fn.name_hash==decl_fnv1a_cstr("memmove");
        if ((!fill && !move && fn.name_hash!=decl_fnv1a_cstr("memcpy")) ||
            (flags & (fill ? CF_NO_BUILTIN_MEMSET : move ? CF_NO_BUILTIN_MEMMOVE : CF_NO_BUILTIN_MEMCPY)) ||
            fn.kind!=SYM_FUNC || fn.linkage!=LINK_EXTERN || fn.is_defined || fn.is_weak ||
            fn.is_alias || fn.asm_name_len || fn.no_return || fn.name_len!=(move ? 7 : 6) ||
            !dev_streq_cstr(tu_str_ptr(*env,cur.src,fn.name_off),fn.name_len,
                            fill ? "memset" : move ? "memmove" : "memcpy"))
            return None;
        const FuncParamRec* p = env->params+ft.members_start;
        if (p[0].type_id!=TID_VOIDPTR || p[1].type_id!=(fill ? TID_I32 : TID_VOIDPTR) ||
            p[2].type_id!=TID_U64) return None;
        return fill ? Fill : move ? Move : Copy;
    }
#endif

    // ---- Expression Parser & Codegen (Precedence Climbing!) ----
    // Emit function call! `fn_val` has either callee function type or fn-ptr type;
    // If `direct_sym >= 0`, emit direct `call sym@PLT`, else callee addr is pushed on stack!
    __device__ __noinline__ ExprVal gen_call(uint32_t fn_tid, int32_t direct_sym, int depth, uint32_t unary_param = TID_VOID) {
        // File-scope symbols are collected before function parsing. Reject
        // a call preceding the first declaration in the same input stream.
        if ((env->compile_flags & CF_ERR_IMPLICIT) && direct_sym>=0 &&
            (uint32_t)direct_sym<env->num_syms && cur.kind()==TK_LPAREN) {
            const SymRec& s = env->syms[direct_sym];
            unsigned here = tag_cur_off(cur.tok_off());
            uint32_t off_mask = env->pch_src ? 0xc0000000u : 0x80000000u;
            if (!((here^s.name_off)&off_mask) && s.name_off>here)
                err_code = -106;
        }
        // Skip calls to empty `[static inline] void foo(...) {}` (`is_inline_asm == 3`) when args have no side effects!
        // Prevents references to undefined linker symbols like `__retpoline_sites` / `__cfi_sites` passed to disabled stubs!
        if (direct_sym >= 0 && (uint32_t)direct_sym < env->num_syms &&
            env->syms[direct_sym].is_inline_asm == 3 && cur.kind() == TK_LPAREN) {
            uint32_t lp = cur.pos;
            uint32_t rp = 0;
            {
                int pd = 1; uint32_t q = lp + 1;
                while (q < cur.end && pd > 0) {
                    if (cur.kinds[q] == TK_LPAREN) pd++;
                    else if (cur.kinds[q] == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
                    q++;
                }
            }
            if (rp > lp) {
                bool pure_args = true;
                for (uint32_t ap = lp + 1; ap < rp; ap++) {
                    uint8_t ak = cur.kinds[ap];
                    if (ak == TK_INC || ak == TK_DEC || ak == TK_ASM || ak == TK_LBRACE ||
                        (ak >= TK_ASSIGN && ak <= TK_OR_ASSIGN)) { pure_args = false; break; }
                    if (ak == TK_IDENT && ap + 1 < rp && cur.kinds[ap + 1] == TK_LPAREN) {
                        int32_t asid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[ap], cur.src + cur.offs[ap], cur.lens[ap]);
                        if (asid < 0 || (env->syms[asid].is_inline_asm != 2 && env->syms[asid].is_inline_asm != 3)) { pure_args = false; break; }
                    }
                }
                if (pure_args) {
                    cur.pos = rp + 1;
                    return {TID_VOID, false, 0, 0};
                }
            }
        }
        // Outlined GPU-side constant/symbol-propagating inlining for `is_inline_asm == 1` & `is_inline_asm == 4`!
        if constexpr (ENABLE_INLINE_ASM) {
            if (direct_sym >= 0 && (uint32_t)direct_sym < env->num_syms &&
                direct_sym != (int32_t)func_sym_id &&
                (env->syms[direct_sym].is_inline_asm == 1 || env->syms[direct_sym].is_inline_asm == 4) &&
                inline_depth < 12 && depth < 112) {
                ExprVal inl_res{};
                if (try_gen_call_inline(direct_sym, depth, inl_res)) return inl_res;
            }
        }
        const TypeRec& ft = env->types[fn_tid];
        uint32_t rtid = (ft.kind == TY_FUNC) ? ft.base : TID_I32;
        bool is_var = (ft.kind == TY_FUNC && ft.is_variadic != 0);
        uint32_t nparams = unary_param != TID_VOID ? 1 : (ft.kind == TY_FUNC) ? ft.members_count : 0;

        bool ret_mem = (ty_is_agg(env->types[rtid]) && classify_sysv_agg(*env, rtid).n_eightbytes == 0 &&
                        env->types[rtid].size > 0 && !a64_simd_count(*env, env->types[rtid]));
        int32_t ret_slot = 0;
        if (ty_is_agg(env->types[rtid]) && env->types[rtid].size > 0) {
            ret_slot = alloc_stack(env->types[rtid].size, env->types[rtid].align);
        }

        // Parse and evaluate arguments right-to-left? No, evaluate left-to-right into temp stack slots
        // so nested calls inside arguments NEVER collide!
#ifdef GPUCC_ARCH_D_ONLY
        static constexpr int MAX_CALL_ARGS = A64_MAX_ARGS;
#else
        static constexpr int MAX_CALL_ARGS = 32;
#endif
        struct ArgSlot {
            uint32_t tid;
            int32_t  rbp_off;
            uint8_t  cls_lo, cls_hi, n_eb; // for structs <= 16B
            bool     is_agg_mem;
        };
        ArgSlot args[MAX_CALL_ARGS];
#ifdef GPUCC_ARCH_D_ONLY
        a64_memory::Kind memory = a64_memory_library(direct_sym,ft);
        int fmt_idx=-1;
        const char* literal_fmt=nullptr;
        bool nonliteral_fmt=false, time_fmt=false;
        uint64_t format_cap = 0;
        uint64_t bounds_warning = 0;
        if ((env->warnings.enabled & (AW_FORMAT | AW_FORMAT_SECURITY | AW_FORMAT_NONLITERAL | AW_TRUNCATION | AW_OVERFLOW | AW_PTR_TRUNC | AW_PTR_OVER)) &&
            direct_sym>=0 &&
            (unsigned)direct_sym<env->num_syms && env->syms[direct_sym].linkage!=LINK_STATIC)
        {
            uint64_t name=env->syms[direct_sym].name_hash;
            fmt_idx=a64_format_index(name);
            if (name==decl_fnv1a_cstr("strftime")) { time_fmt=true; fmt_idx=2; }
            if (name==decl_fnv1a_cstr("sprintf")) bounds_warning=AW_OVERFLOW | AW_PTR_OVER;
            if (name==decl_fnv1a_cstr("snprintf")) bounds_warning=AW_TRUNCATION | AW_PTR_TRUNC;
        }
#endif
        int nargs = 0;
        int32_t f_before_args = frame_used;
        bool any_arg_expr_alloc = false;

        cur.match(TK_LPAREN);
        while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) {
            uint32_t arg_before = cur.pos;
            int32_t f_pre_arg = frame_used;
#ifdef GPUCC_ARCH_D_ONLY
            unsigned arg_ir = a.pos;
#endif
            ExprVal av;
            uint8_t ak0 = cur.kind();
            uint8_t ak1 = cur.kind(1);
#ifdef GPUCC_ARCH_D_ONLY
            if (nargs==0 && (bounds_warning & AW_OVERFLOW) && ak0==TK_IDENT && ak1==TK_COMMA) {
                int li=find_local(cur.tok_val(),cur.tok_str(),cur.tok_len());
                if (li>=0) {
                    const TypeRec& dst=env->types[sc->locals[li].type_id];
                    if (dst.kind==TY_ARRAY && env->types[dst.base].size==1) format_cap=dst.size;
                }
            }
            if (nargs==1 && (bounds_warning & AW_TRUNCATION) && ak0==TK_INT && ak1==TK_COMMA)
                format_cap=cur.tok_val();
            if (nargs==fmt_idx && ak0==TK_IDENT && (ak1==TK_RPAREN || ak1==TK_COMMA))
                nonliteral_fmt=true;
#endif
            bool arg_fast = false;
            if (ak1 == TK_COMMA || ak1 == TK_RPAREN) {
                if (ak0 == TK_INT) {
                    uint64_t val = cur.tok_val();
                    a.mov_ri64(RAX, val);
                    av = {int_lit_type(val, cur.tok_flags()), false, 0, 0};
                    cur.pos++; arg_fast = true;
                } else if (ak0 == TK_CHAR) {
                    a.mov_ri64(RAX, cur.tok_val());
                    av = {(cur.tok_flags() & TF_WIDE) ? wchar_tid(*env) : TID_I32, false, 0, 0};
                    cur.pos++; arg_fast = true;
                } else if (ak0 == TK_STR) {
                    uint32_t elem = string_tid(cur, *env);
                    uint32_t slen = 0;
                    uint32_t roff = emit_string_to_rodata(cur, *env, slen);
#ifdef GPUCC_ARCH_D_ONLY
                    if (nargs==fmt_idx && env->types[elem].size==1 && slen && roff<env->rodata_cap &&
                        slen<=env->rodata_cap-roff && env->rodata[roff+slen-1]==0)
                        literal_fmt=(const char*)env->rodata+roff;
#endif
                    a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
                    av = {tu_make_array(*env, elem, slen / env->types[elem].size, true), true, 0, 0};
                    arg_fast = true;
                } else if (ak0 == TK_IDENT) {
                    int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                    if (li >= 0) {
                        const LocalVar& lv = sc->locals[li];
                        if (lv.kind == 3) {
                            a.mov_ri64(RAX, (uint64_t)lv.enum_val);
                            av = {lv.type_id ? lv.type_id : TID_I32, false, 0, 0};
                            cur.pos++; arg_fast = true;
                        } else if (lv.kind == 0) {
                            const TypeRec& lt = env->types[lv.type_id];
                            if (!ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                                lt.kind != TY_I128 && lt.kind != TY_U128 && lt.kind != TY_VOID && lt.kind != TY_FUNC) {
                                emit_load(lv.type_id, RBP, lv.rbp_off);
                                av = {lv.type_id, true, 0, 0};
                                cur.pos++; arg_fast = true;
                            }
                        }
                    }
                }
            }
            if (!arg_fast && (env->compile_flags & CF_NO_SSE) && nargs < (int)nparams) {
                uint32_t ptid = unary_param != TID_VOID ? unary_param : env->params[ft.members_start + nargs].type_id;
                if (ty_is_int(env->types[ptid])) {
                    uint32_t ae = scan_expr_end(cur.pos, true);
                    if (ae > cur.pos && try_emit_const_fp_as_int(cur.pos, ae, ptid)) {
                        cur.pos = ae;
                        av = {ptid, false, 0, 0};
                        arg_fast = true;
                    }
                }
            }
            if (!arg_fast) av = gen_assign(depth + 1);
            if (frame_used != f_pre_arg) any_arg_expr_alloc = true;
            uint32_t atid = ty_decay(*env, av.type_id);

#ifdef GPUCC_ARCH_D_ONLY
            // Inspect the argument before parameter conversions erase
            // its signedness, width and floating-point category.
            if (!nargs && (env->warnings.enabled & AW_ABSOLUTE) &&
                !(env->compile_flags & CF_NO_BUILTIN) && direct_sym>=0 &&
                (unsigned)direct_sym<env->num_syms && nparams==1) {
                const SymRec& fn=env->syms[direct_sym];
                const TypeRec& arg=env->types[atid];
                uint64_t h=fn.name_hash;
                unsigned width=h==decl_fnv1a_cstr("abs") ? 4 :
                    (h==decl_fnv1a_cstr("labs") || h==decl_fnv1a_cstr("llabs")) ? 8 : 0;
                if (width && fn.linkage!=LINK_STATIC && !fn.is_defined && !fn.asm_name_len &&
                    (ty_is_float(arg) || (ty_is_int(arg) && (arg.is_unsigned || arg.size>width))))
                    warnings |= AW_ABSOLUTE;
            }
#endif
            // Convert argument to parameter type (or default argument promotions for variadics!)
            if (nargs < (int)nparams) {
                uint32_t ptid = unary_param != TID_VOID ? unary_param : env->params[ft.members_start + nargs].type_id;
                if (!ty_is_agg(env->types[ptid]) || env->types[ptid].kind == TY_I128 || env->types[ptid].kind == TY_U128) {
                    implicit_cast(atid, ptid);
                    atid = ptid;
                }
            } else {
                // Default argument promotions (C99 §6.5.2.2): float -> double, small ints -> int
                if (env->types[atid].kind == TY_F32 || env->types[atid].kind == TY_FP16) {
                    emit_cast(atid, TID_F64); atid = TID_F64;
                } else if (ty_is_int(env->types[atid]) && env->types[atid].size < 4) {
                    uint32_t p = ty_int_promote(*env, atid);
                    emit_cast(atid, p);
                    atid = p;
                }
            }

#ifdef GPUCC_ARCH_D_ONLY
            // Keep the normal argument evaluation, conversions and diagnostics.
            // The first two slots survive nested calls while evaluating the size.
            if (memory!=a64_memory::None) {
                int64_t fill;
                if (nargs==1 && memory==a64_memory::Fill && a.try_get_single_imm(arg_ir,fill) &&
                    !(fill & 255)) memory = a64_memory::Zero;
                unsigned bytes;
                if (nargs==2 && cur.kind()==TK_RPAREN && a.take_a64_memory_size(arg_ir,bytes)) {
                    cur.pos++;
                    a.mov_rm64(RDI,RBP,args[0].rbp_off);
                    if (bytes && memory!=a64_memory::Zero) a.mov_rm64(RSI,RBP,args[1].rbp_off);
                    a.a64_memory_op(memory,bytes);
                    if (!any_arg_expr_alloc) frame_used = f_before_args;
                    return {rtid,false,0,0};
                }
            }
#endif
            if (nargs == MAX_CALL_ARGS && (env->compile_flags & CF_AARCH64)) err_code = -116;
            if (nargs < MAX_CALL_ARGS) {
                ArgSlot& as = args[nargs++];
                as.tid = atid;
                as.cls_lo = as.cls_hi = as.n_eb = 0;
                as.is_agg_mem = false;
                if (ty_is_agg(env->types[atid])) {
                    uint32_t sz = env->types[atid].size;
                    as.rbp_off = alloc_stack(sz ? sz : 8, a64_vector_count(*env, env->types[atid]) ? 16 : 8);
                    emit_store(atid, RBP, as.rbp_off);
                    if ((env->compile_flags & CF_AARCH64) && a64_indirect_struct(*env, env->types[atid])) {
                        // B.4 replaces a caller-owned copy with a pointer.
                        a.lea(RAX, RBP, as.rbp_off, sz);
                        as.rbp_off = alloc_stack(8, 8);
                        a.mov_mr64(RBP, as.rbp_off, RAX);
                        as.tid = TID_VOIDPTR;
                    }
                    SysvClass sc_cls = classify_sysv_agg(*env, atid);
                    as.cls_lo = sc_cls.lo; as.cls_hi = sc_cls.hi; as.n_eb = sc_cls.n_eightbytes;
                    as.is_agg_mem = (sc_cls.n_eightbytes == 0 && sz > 0);
                } else {
                    as.rbp_off = alloc_stack(8, 8);
                    if (ty_is_float(env->types[atid])) {
                        if (env->types[atid].kind == TY_F32) a.movss_mx(RBP, as.rbp_off, XMM0);
                        else if (ty_is_half(env->types[atid])) emit_store(atid,RBP,as.rbp_off);
                        else a.movsd_mx(RBP, as.rbp_off, XMM0);
                    } else {
                        a.mov_mr64(RBP, as.rbp_off, RAX);
                    }
                }
            }
            if (!cur.match(TK_COMMA)) break;
            if (cur.pos == arg_before) break;
        }
        cur.match(TK_RPAREN);

#ifdef GPUCC_ARCH_D_ONLY
        if (nonliteral_fmt) {
            if (!time_fmt && nargs==fmt_idx+1 && (env->warnings.enabled & AW_FORMAT_SECURITY))
                warnings |= AW_FORMAT_SECURITY;
            else warnings |= env->warnings.enabled & AW_FORMAT_NONLITERAL;
        }
        if (literal_fmt && format_cap) {
            bool pointer_format=false;
            if (a64_min_format_size(literal_fmt,pointer_format)>format_cap) {
                uint64_t group = pointer_format ? AW_PTR_TRUNC | AW_PTR_OVER : AW_TRUNCATION | AW_OVERFLOW;
                warnings |= env->warnings.enabled & bounds_warning & group;
            }
        }
        if (literal_fmt && (env->warnings.enabled & AW_FORMAT) && !err_code) {
            if (time_fmt) {
                if (env->warnings.format_level_two && a64_short_year(literal_fmt)) warnings |= AW_FORMAT;
            } else if (!a64_printf_matches(*env,literal_fmt,fmt_idx+1,nargs,args)) warnings |= AW_FORMAT;
        }
#endif
        // Save indirect callee function pointer if not direct call
        int32_t fn_ptr_slot = 0;
        if (direct_sym < 0) {
            fn_ptr_slot = alloc_stack(8, 8);
            a.pop(RAX);
            a.mov_mr64(RBP, fn_ptr_slot, RAX);
        }

        // Assign scalar arguments to registers before laying out the stack.
        // Virtual registers 16 and 17 carry AAPCS64 arguments x6 and x7.
        static const uint8_t GP_REGS[8] = {RDI, RSI, RDX, RCX, R8, R9, 16, 17};
        const int gp_limit = (env->compile_flags & CF_AARCH64) ? 8 : 6;
        int gp_idx = ret_mem && !(env->compile_flags & CF_AARCH64) ? 1 : 0;
        int fp_idx = 0;
        int stack_qwords = 0;
        bool on_stack[MAX_CALL_ARGS];

        for (int i = 0; i < nargs; i++) {
            on_stack[i] = false;
            const TypeRec& at = env->types[args[i].tid];
            if (a64_empty_record(*env,at)) continue;
            if (a64_wide_int(*env,at)) {
                gp_idx=(gp_idx+1)&~1;
                if (gp_idx==gp_limit) stack_qwords=(stack_qwords+1)&~1;
            }
            if (int nq = a64_simd_count(*env, at)) {
                if (fp_idx + nq <= 8) fp_idx += nq;
                else {
                    fp_idx = 8;
                    on_stack[i] = true;
                    if (at.size==16*nq) stack_qwords = (stack_qwords+1)&~1;
                    stack_qwords += (at.size+7)/8;
                }
            } else if (ty_is_agg(at)) {
                if (args[i].is_agg_mem) {
                    on_stack[i] = true;
                    stack_qwords += (int)((at.size + 7) / 8);
                } else {
                    int need_gp = (args[i].cls_lo == SYSV_INT ? 1 : 0) + (args[i].n_eb == 2 && args[i].cls_hi == SYSV_INT ? 1 : 0);
                    int need_fp = (args[i].cls_lo == SYSV_SSE ? 1 : 0) + (args[i].n_eb == 2 && args[i].cls_hi == SYSV_SSE ? 1 : 0);
                    if (gp_idx + need_gp <= gp_limit && fp_idx + need_fp <= 8) {
                        gp_idx += need_gp;
                        fp_idx += need_fp;
                    } else {
                        // AAPCS64 C.13 exhausts general registers if the
                        // whole composite cannot fit, even for later scalars.
                        if (env->compile_flags & CF_AARCH64) gp_idx = gp_limit;
                        on_stack[i] = true;
                        stack_qwords += (int)((at.size + 7) / 8);
                    }
                }
            } else if (ty_is_float(at)) {
                if (fp_idx < 8) fp_idx++;
                else { on_stack[i] = true; stack_qwords++; }
            } else {
                if (gp_idx < gp_limit) gp_idx++;
                else { on_stack[i] = true; stack_qwords++; }
            }
        }

        if (env->compile_flags & CF_AARCH64) {
            // A discarded half result still uses the floating-point PCS,
            // even when there is no load or conversion in the caller.
            if ((env->compile_flags & CF_NO_SSE) && ty_is_half(env->types[rtid])) err_code=-105;
            if (!a64_abi_type(*env, rtid)) err_code = -101;
            for (int i = 0; i < nargs; i++)
                if (!a64_abi_type(*env, args[i].tid)) err_code = -101;
        }
        // Dynamic 16-byte stack alignment + stack arg space!
        int32_t stack_bytes = ((stack_qwords * 8 + 15) & ~15);
        a.mov_rr64(R11, RSP);
        a.sub_ri64(RSP, 16);
        a.and_ri64(RSP, -16);
        a.mov_mr64(RSP, 0, R11); // saved original RSP at [rsp + stack_bytes]!
        if (stack_bytes > 0) a.sub_ri64(RSP, stack_bytes);

        // Populate stack arguments at [rsp + off]
        int32_t stk_off = 0;
        for (int i = 0; i < nargs; i++) {
            if (!on_stack[i]) continue;
            const TypeRec& at = env->types[args[i].tid];
            if (a64_vector_count(*env, at) || a64_wide_int(*env,at)) stk_off = (stk_off + 15) & ~15;
            if (ty_is_agg(at)) {
                int nq = (int)((at.size + 7) / 8);
                for (int q = 0; q < nq; q++) {
                    a.mov_rm64(RAX, RBP, args[i].rbp_off + q * 8);
                    a.mov_mr64(RSP, stk_off + q * 8, RAX);
                }
                stk_off += nq * 8;
            } else {
                a.mov_rm64(RAX, RBP, args[i].rbp_off);
                a.mov_mr64(RSP, stk_off, RAX);
                stk_off += 8;
            }
        }

        // Populate register arguments
        gp_idx = 0;
        fp_idx = 0;
        if (ret_mem && !(env->compile_flags & CF_AARCH64)) {
            a.lea(GP_REGS[gp_idx++], RBP, ret_slot, env->types[rtid].size ? env->types[rtid].size : 8);
        }
        for (int i = 0; i < nargs; i++) {
            if (on_stack[i]) continue;
            const TypeRec& at = env->types[args[i].tid];
            if (a64_empty_record(*env,at)) continue;
#ifdef GPUCC_ARCH_D_ONLY
            if (int nq = a64_simd_count(*env, at)) {
                a.lea(R10, RBP, args[i].rbp_off, at.size);
                a.a64_simd_mem(false, fp_idx, nq, at.size);
                fp_idx += nq;
            } else
#endif
            if (ty_is_agg(at)) {
                if (a64_wide_int(*env,at)) gp_idx=(gp_idx+1)&~1;
                if (args[i].cls_lo == SYSV_INT) a.mov_rm64(GP_REGS[gp_idx++], RBP, args[i].rbp_off);
                else if (args[i].cls_lo == SYSV_SSE) a.movsd_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off);
                if (args[i].n_eb == 2) {
                    if (args[i].cls_hi == SYSV_INT) a.mov_rm64(GP_REGS[gp_idx++], RBP, args[i].rbp_off + 8);
                    else if (args[i].cls_hi == SYSV_SSE) a.movsd_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off + 8);
                }
            } else if (ty_is_float(at)) {
                if (at.kind == TY_F32) a.movss_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off);
#ifdef GPUCC_ARCH_D_ONLY
                else if (ty_is_half(at)) a.load_h((uint8_t)fp_idx++,RBP,args[i].rbp_off);
#endif
                else a.movsd_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off);
            } else {
                a.mov_rm64(GP_REGS[gp_idx++], RBP, args[i].rbp_off);
            }
        }

        // SysV AMD64 variadic rule: AL = number of XMM registers passed (0..8)
        if (is_var || nparams == 0) {
            a.mov_ri32(RAX, (uint32_t)fp_idx);
        }

        if (ret_mem && (env->compile_flags & CF_AARCH64))
            a.lea(RAX, RBP, ret_slot, env->types[rtid].size); // x8, separate from argument registers
        if (direct_sym >= 0) {
            a.call_sym((uint32_t)direct_sym);
        } else {
            a.mov_rm64(R10, RBP, fn_ptr_slot);
            a.call_r64(R10);
        }

        // Restore original RSP!
        if (stack_bytes > 0) a.add_ri64(RSP, stack_bytes);
        a.mov_rm64(RSP, RSP, 0);
        // Reclaim dead call-argument & fn-ptr temp slots (cuts kernel stack frame sizes ~2-3x!)
        if (!any_arg_expr_alloc && frame_used > f_before_args) frame_used = f_before_args;

        // Handle struct return values (copy from rax:rdx / xmm0:xmm1 into ret_slot and return addr in RAX!)
        if (ty_is_agg(env->types[rtid]) && env->types[rtid].size > 0) {
#ifdef GPUCC_ARCH_D_ONLY
            if (unsigned nq = a64_simd_count(*env, env->types[rtid])) {
                a.lea(R10, RBP, ret_slot, env->types[rtid].size);
                a.a64_simd_mem(true, 0, nq, env->types[rtid].size);
            } else
#endif
            if (!ret_mem) {
                SysvClass rc = classify_sysv_agg(*env, rtid);
                int gp_r = 0, fp_r = 0;
                if (rc.lo == SYSV_INT) { a.mov_mr64(RBP, ret_slot, gp_r == 0 ? RAX : second_result_reg()); gp_r++; }
                else if (rc.lo == SYSV_SSE) { a.movsd_mx(RBP, ret_slot, (uint8_t)fp_r++); }
                if (rc.n_eightbytes == 2) {
                    if (rc.hi == SYSV_INT) { a.mov_mr64(RBP, ret_slot + 8, gp_r == 0 ? RAX : second_result_reg()); gp_r++; }
                    else if (rc.hi == SYSV_SSE) { a.movsd_mx(RBP, ret_slot + 8, (uint8_t)fp_r++); }
                }
            }
            a.lea(RAX, RBP, ret_slot, env->types[rtid].size ? env->types[rtid].size : 8);
        } else {
            // Normalize small return types (SysV allows upper bits of RAX to be garbage for <32b returns!)
            const TypeRec& rt = env->types[rtid];
            if (rt.kind == TY_I8) a.movsx_rr8(RAX, RAX);
            else if (rt.kind == TY_U8 || rt.kind == TY_BOOL) a.movzx_rr8(RAX, RAX);
            else if (rt.kind == TY_I16) a.movsx_rr16(RAX, RAX);
            else if (rt.kind == TY_U16) a.movzx_rr16(RAX, RAX);
            else if (rt.kind == TY_I32) a.movsxd_rr(RAX, RAX);
            else if (rt.kind == TY_ENUM) {
                if (rt.size == 1) { if (rt.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
                else if (rt.size == 2) { if (rt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
                else if (rt.size == 4) { if (rt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
            }
            else if (rt.kind == TY_U32) a.mov_rr32(RAX, RAX);
        }

        return {rtid, false, 0, 0};
    }

    // A placeholder value only lets callers unwind. Stop consuming this
    // range so an unparsed operand cannot be treated as another statement.
    __device__ __forceinline__ bool expression_too_deep(int depth) {
        if (depth <= 128) return false;
        err_code = -117;
        // x86 lowering reuses the job error field. Keep the TU failure
        // independent of that field and of any speculative IR rewinds.
        atomicExch(&env->expression_exhausted, 1u);
        cur.pos = cur.end;
        return true;
    }

    // Evaluate lvalue address into RAX (does NOT dereference final object!)
    __device__ __noinline__ ExprVal gen_addr(int depth, bool taking_address = false) {
        if (expression_too_deep(depth)) return {TID_I32, true, 0, 0};
        uint8_t k = cur.kind();
        if (k == TK_STAR) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            uint32_t dt = ty_decay(*env, v.type_id);
            uint32_t elem = (env->types[dt].kind == TY_PTR) ? env->types[dt].base : TID_I8;
            return {elem, true, 0, 0, env->types[elem].addr_space};
        }
        if (k == TK_LPAREN) {
            // GNU statement expression `({ ...; ptr; })->field` (e.g. `&PF_NO_TAIL(page, 1)->flags`!)
            if (cur.kind(1) == TK_LBRACE) {
                ExprVal v = gen_primary(depth + 1);
                v.is_lval = false; // RAX already holds the evaluated rvalue pointer, NOT ptr-to-ptr!
                return gen_postfix_addr(v, depth + 1, taking_address);
            }
            // Check compound literal `(Type){ ... }` or cast `(Type)expr` vs grouped expr `(expr)`
            TokCursor probe{cur.ts, cur.pos + 1, cur.end};
            LocalTypedefTable lt = get_ltabs();
            bool probe_is_ty = is_type_start(probe, *env) ||
                (probe.kind() == TK_IDENT && lt.find(cur.ts->d_src, probe.tok_val(), probe.tok_str(), probe.tok_len()) >= 0);
            if (!probe_is_ty) {
                uint32_t save_p = cur.pos + 1;
                uint32_t save_c = a.pos;
                uint32_t save_r = a.num_relocs;
                cur.pos++;
                ExprVal v = gen_addr(depth + 1, taking_address);
                if (cur.kind() != TK_RPAREN) {
                    // Inner expression was a non-lvalue like `(p + 4)` or `(c ? p : q)` -> evaluate as rvalue!
                    cur.pos = save_p;
                    a.pos = save_c;
                    a.num_relocs = save_r;
                    v = gen_expr(depth + 1);
                    v.is_lval = false;
                }
                cur.match(TK_RPAREN);
                return gen_postfix_addr(v, depth + 1, taking_address);
            }
        }
        // Start with primary lvalue (ident / string / compound literal) then postfix `.`, `->`, `[]`
        ExprVal base = gen_primary_addr(depth + 1);
        return gen_postfix_addr(base, depth + 1, taking_address);
    }

#ifdef GPUCC_ARCH_D_ONLY
    // Fold exact, normal-to-normal scaling of a floating literal. Leave
    // dynamic exponents, rounding, range errors and special values to libm.
    __device__ bool fold_a64_ldexp(bool single) {
        unsigned i=2;
        bool neg=cur.kind(i)==TK_MINUS;
        if (neg || cur.kind(i)==TK_PLUS) ++i;
        if (cur.kind(i)!=TK_FLOAT || (cur.tok_flags(i)&TF_LDOUBLE) ||
            cur.kind(i+1)!=TK_COMMA) return false;
        uint64_t bits=cur.tok_val(i);
        bool narrow=cur.tok_flags(i)&TF_FLOAT32;
        i+=2;
        bool down=cur.kind(i)==TK_MINUS;
        if (down || cur.kind(i)==TK_PLUS) ++i;
        if (cur.kind(i)!=TK_INT || cur.tok_val(i)>2046 || cur.kind(i+1)!=TK_RPAREN) return false;
        int shift=(int)cur.tok_val(i)*(down ? -1 : 1);
        int exp=(int)((bits>>52)&2047);
        if (!exp || exp==2047 || exp+shift<=0 || exp+shift>=2047) return false;
        // Token values are binary64, including literals with an f suffix.
        // Only skip a binary32 conversion if it would be exact.
        constexpr int lo=1023-126, hi=1023+127;
        constexpr uint64_t lost=(1ULL<<(52-23))-1;
        if ((single || narrow) && (exp<lo || exp>hi || (bits&lost))) return false;
        if (single && (exp+shift<lo || exp+shift>hi)) return false;
        bits+=uint64_t(shift)<<52;
        if (neg) bits^=1ULL<<63;
        emit_float_imm(bits,single);
        cur.pos+=i+2;
        return true;
    }

    __device__ __noinline__ bool gen_a64_math(A64Fp fn, int depth, ExprVal& result) {
        unsigned tid=fn.single ? TID_F32 : TID_F64;
        unsigned ret=fn.op==A64Fp::Lrint ? TID_I64 : tid;
        unsigned count=fn.arity();
        if (!fn.builtin) {
            if (env->compile_flags & CF_NO_BUILTIN) return false;
            uint64_t h=cur.tok_val();
            const char* nm=cur.tok_str();
            unsigned nl=cur.tok_len();
            if (find_local(h,nm,nl)>=0) return false;
            int id=tu_find_sym(*env,cur.src,env->sym_hash,h,nm,nl);
            if (id<0) return false;
            const SymRec& sym=env->syms[id];
            if (sym.kind!=SYM_FUNC || sym.is_defined || sym.linkage==LINK_STATIC ||
                sym.asm_name_len || sym.alias_len) return false;
            // Defer diagnostics for calls preceding their prototype to gen_call.
            unsigned here=tag_cur_off(cur.tok_off());
            uint32_t off_mask=env->pch_src ? 0xc0000000u : 0x80000000u;
            if ((env->compile_flags & CF_ERR_IMPLICIT) &&
                !((here^sym.name_off)&off_mask) && sym.name_off>here) return false;
            const TypeRec& ft=env->types[sym.type_id];
            if (ft.kind!=TY_FUNC || ft.is_variadic || ft.members_count!=count ||
                env->types[ft.base].kind!=env->types[ret].kind ||
                ft.members_start>env->max_params || count>env->max_params-ft.members_start) return false;
            for (unsigned i=0; i<count; ++i) {
                unsigned param=env->params[ft.members_start+i].type_id;
                unsigned want=fn.op==A64Fp::Ldexp && i==1 ? TID_I32 : tid;
                if (env->types[param].kind!=env->types[want].kind) return false;
            }
        }
        result={ret,false,0,0};
        if (fn.op==A64Fp::Ldexp) return fold_a64_ldexp(fn.single);
        if ((fn.op==A64Fp::Sqrt || fn.op==A64Fp::Lrint) && !(env->compile_flags & CF_NO_MATH_ERRNO)) {
            if (!fn.builtin) return false;
            // Explicit builtins still need libm when errno is observable.
            const char* name=fn.op==A64Fp::Lrint ? (fn.single ? "lrintf" : "lrint") :
                                                   (fn.single ? "sqrtf" : "sqrt");
            int id=find_or_add_extern_func(name,dev_strlen(name),ret);
            if (id<0) { err_code=-99; return true; }
            cur.pos++;
            result=gen_call(env->syms[id].type_id,id,depth+1,tid);
            return true;
        }

        // Save converted operands across arbitrary nested expressions and
        // calls. Reuse only our own slots, as for ordinary call arguments.
        cur.pos+=2;
        int before=frame_used;
        int slot=count>1 ? alloc_stack(8*(count-1),8) : 0;
        int after=frame_used;
        for (unsigned i=0; i<count; ++i) {
            if (i && !cur.match(TK_COMMA)) { err_code=-102; return true; }
            ExprVal v=gen_assign(depth+1);
            if (fn.op==A64Fp::Abs && (env->warnings.enabled & AW_ABSOLUTE)) {
                const TypeRec& arg=env->types[v.type_id];
                if (ty_is_int(arg) || (ty_is_float(arg) && arg.size>env->types[tid].size))
                    warnings |= AW_ABSOLUTE;
            }
            emit_cast(v.type_id,tid);
            if (i+1<count) a.movsd_mx(RBP,slot+8*(int)i,XMM0);
        }
        if (!cur.match(TK_RPAREN)) err_code=-102;
        if (count==3) a.movsd_xm(XMM2,RBP,slot);
        if (count>=2) a.movsd_xm(XMM1,RBP,slot+(count==3 ? 8 : 0));
        if (frame_used==after) frame_used=before;
        a.a64_fp(fn.op,fn.single);
        return true;
    }
#endif

    __device__ __noinline__ ExprVal gen_primary_addr(int depth) {
        if (cur.kind() == TK_IDENT) {
            uint64_t h = cur.tok_val();
            const char* nm = cur.tok_str();
            uint32_t nl = cur.tok_len();
            cur.pos++;
            int32_t li = find_local(h, nm, nl);
            if (li >= 0) {
                LocalVar& lv = sc->locals[li];
                if (lv.kind == 0) {
                    if (lv.known_kind == 1 || lv.known_kind == 2) { lv.known_kind = 0; const_memo_epoch++; } // address taken / mutated via pointer!
                    uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8;
                    a.lea(RAX, RBP, lv.rbp_off, lsz);
                    return {lv.type_id, true, 0, 0};
                } else if (lv.kind == 4) {
                    // VLA: stack slot holds base pointer to VLA buffer (already a value, not ptr-to-ptr!)
                    a.mov_rm64(RAX, RBP, lv.rbp_off);
                    return {lv.type_id, false, 0, 0};
                } else if (lv.kind == 1 || lv.kind == 5) {
                    emit_sym_addr(RAX, (uint32_t)lv.rbp_off);
                    return {lv.type_id, true, 0, 0};
                }
            }
            uint64_t pt_sym0 = prof ? clock64() : 0ULL;
            int32_t sid = find_global_sym_cached(h, nm, nl);
            if (prof) { prof->clk_sym += (clock64() - pt_sym0); prof->cnt_sym++; }
            if (sid >= 0) {
                if (env->syms[sid].kind == SYM_FUNC && cur.kind() == TK_LPAREN) {
                    ExprVal rv = gen_call(env->syms[sid].type_id, sid, depth + 1);
                    rv.is_lval = false;
                    return rv;
                }
                emit_sym_addr(RAX, (uint32_t)sid);
                return {env->syms[sid].type_id, true, 0, 0};
            }
            a.mov_ri64(RAX, 0);
            return {TID_I32, true, 0, 0};
        }
        if (cur.kind() == TK_STR) {
            uint32_t elem = string_tid(cur, *env);
            uint32_t slen = 0;
            uint32_t roff = emit_string_to_rodata(cur, *env, slen);
            a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
            return {tu_make_array(*env, elem, slen / env->types[elem].size, true), true, 0, 0};
        }
        if (cur.kind() == TK_LPAREN) {
            TokCursor probe{cur.ts, cur.pos + 1, cur.end};
            LocalTypedefTable lt = get_ltabs();
            bool probe_is_ty = is_type_start(probe, *env) ||
                (probe.kind() == TK_IDENT && lt.find(cur.ts->d_src, probe.tok_val(), probe.tok_str(), probe.tok_len()) >= 0);
            if (probe_is_ty) {
                cur.pos++;
                uint32_t tid = parse_type_name(cur, *env, 0, &lt);
                cur.match(TK_RPAREN);
                if (cur.kind() == TK_LBRACE) {
                    if (env->types[tid].kind == TY_ARRAY && !env->types[tid].is_complete) {
                        uint32_t cnt = count_init_array_len(cur, *env);
                        tid = tu_make_array(*env, env->types[tid].base, cnt, true);
                    }
                    int32_t slot = alloc_stack(env->types[tid].size, env->types[tid].align);
                    gen_local_init(tid, slot, false, depth + 1);
                    a.lea(RAX, RBP, slot, env->types[tid].size ? env->types[tid].size : 8);
                    return {tid, true, 0, 0};
                }
                // Cast expression `(Type*)expr` used as base of `((Type*)expr)[i]` or `((Type*)expr)->f`!
                // RAX holds the cast pointer VALUE (NOT an lvalue pointer-to-pointer!).
                ExprVal v = gen_unary(depth + 1);
                emit_cast(ty_decay(*env, v.type_id), tid);
                return {tid, false, 0, 0};
            }
        }
        // Fallback: evaluate as value (RAX holds value, NOT address-of-pointer!)
        ExprVal fv = gen_primary(depth + 1);
        fv.is_lval = false;
        return fv;
    }

    // GNU pointer arithmetic uses a one-byte stride for void and
    // function pointers. Diagnose these extensions before folding an
    // immediate offset (including zero) or expanding an increment.
    __device__ unsigned arithmetic_size(unsigned tid, bool stride=true) {
        const TypeRec& t = env->types[tid];
        if (t.kind==TY_VOID || t.kind==TY_FUNC) {
            if (env->compile_flags & CF_ERR_POINTER_ARITH) err_code=-110;
            else warnings |= env->warnings.enabled & AW_POINTER_ARITH;
            if (env->compile_flags & CF_AARCH64) return 1;
        }
        return stride && !t.size ? 1 : t.size;
    }

    __device__ __noinline__ ExprVal gen_postfix_addr(ExprVal v, int depth, bool taking_address) {
        while (cur.pos < cur.end) {
            uint8_t k = cur.kind();
            if (k == TK_LBRACK) {
                cur.pos++;
                bool was_ptr = (env->types[v.type_id].kind == TY_PTR);
                // If v is a pointer lvalue (not array), load pointer value first!
                if (was_ptr && v.is_lval) {
                    if (v.addr_space) a.set_next_seg(v.addr_space);
                    a.mov_rm64(RAX, RAX, 0);
                }
                uint32_t ptid = ty_decay(*env, v.type_id);
                uint32_t elem_tid = (env->types[ptid].kind == TY_PTR) ? env->types[ptid].base : TID_I8;
                uint8_t new_as = was_ptr ? env->types[elem_tid].addr_space : (v.addr_space ? v.addr_space : env->types[elem_tid].addr_space);
                a.push(RAX);
                ExprVal iv = gen_expr(depth + 1);
                cur.match(TK_RBRACK);
                if (ty_is_float(env->types[iv.type_id])) emit_cast(iv.type_id, TID_I64);
                uint32_t esz = arithmetic_size(elem_tid);
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.pop(RCX);
                a.add_rr64(RAX, RCX);
                v = {elem_tid, true, 0, 0, new_as};
            } else if (k == TK_DOT || k == TK_ARROW) {
                bool is_arrow = (k == TK_ARROW);
                cur.pos++;
                uint8_t new_as = v.addr_space;
                if (is_arrow) {
                    if (v.is_lval && env->types[v.type_id].kind == TY_PTR) {
                        if (v.addr_space) a.set_next_seg(v.addr_space);
                        a.mov_rm64(RAX, RAX, 0);
                    }
                    uint32_t dt = ty_decay(*env, v.type_id);
                    if (env->types[dt].kind == TY_PTR) v.type_id = env->types[dt].base;
                    new_as = env->types[v.type_id].addr_space;
                }
                FieldRec f{}; uint32_t ex = 0;
                if (cur.kind() == TK_IDENT) {
                    find_field_cached(v.type_id, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex);
                    cur.pos++;
                }
                uint32_t off = f.offset + ex;
                if (taking_address && (env->warnings.enabled & AW_PACKED_ADDR) &&
                    cur.kind()!=TK_ARROW && cur.kind()!=TK_DOT && cur.kind()!=TK_LBRACK) {
                    const TypeRec& base = env->types[v.type_id];
                    unsigned align = env->types[f.type_id].align;
                    if (align && (base.align<align || off%align))
                        warnings |= AW_PACKED_ADDR;
                }
                if (off > 0) a.add_ri64(RAX, (int32_t)off);
                if (!new_as) new_as = env->types[f.type_id].addr_space;
                v = {f.type_id, true, f.bit_offset, f.bit_width, new_as};
            } else if (k == TK_LPAREN) {
                // Function call returning struct or pointer used as base of .field or [i]!
                uint32_t ftid = v.type_id;
                if (env->types[ftid].kind == TY_PTR) {
                    if (v.is_lval) a.mov_rm64(RAX, RAX, 0);
                    ftid = env->types[ftid].base;
                }
                a.push(RAX);
                v = gen_call(ftid, -1, depth + 1);
            } else {
                break;
            }
        }
        return v;
    }

#ifdef GPUCC_ARCH_D_ONLY
    // Resolve direct local member expressions without evaluating an
    // arbitrary object-size operand or dereferencing the data pointer.
    __device__ __noinline__ bool counted_member(bool address, uint32_t& result) {
        bool indirect = cur.kind(1) == TK_ARROW;
        if (cur.kind() != TK_IDENT || (!indirect && cur.kind(1) != TK_DOT) ||
            cur.kind(2) != TK_IDENT || cur.kind(3) != (address ? TK_RPAREN : TK_COMMA)) return false;
        int id = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
        if (id < 0 || sc->locals[id].kind != 0) return false;
        const LocalVar& local = sc->locals[id];
        uint32_t base = local.type_id;
        if (indirect) {
            if (env->types[base].kind != TY_PTR) return false;
            base = env->types[base].base;
        }
        FieldRec f{};
        unsigned extra = 0;
        if (!find_field_cached(base,cur.tok_val(2),cur.tok_str(2),cur.tok_len(2),f,extra)) return false;
        const TypeRec& t = env->types[f.type_id];
        if (t.kind != TY_ARRAY && t.kind != TY_PTR) return false;
        if (!f.count_field || f.count_field > env->max_fields) return false;
        const FieldRec& count = env->fields[f.count_field-1];
        const TypeRec& ct = env->types[count.type_id];
        if (!ty_is_int(ct) || ct.size > 8 || count.bit_width) return false;
        if (indirect) a.mov_rm64(RAX, RBP, local.rbp_off);
        else a.lea(RAX, RBP, local.rbp_off, env->types[base].size);
        if (address) {
            a.add_ri64(RAX, extra + count.offset);
            result = tu_make_ptr(*env, count.type_id);
        } else {
            emit_load(count.type_id, RAX, extra + count.offset);
            unsigned size = env->types[t.base].size;
            if (size != 1) a.imul_rri64(RAX, RAX, size);
            result = TID_U64;
        }
        cur.pos += 3;
        return true;
    }
#endif

#ifdef GPUCC_ARCH_D_ONLY
    __device__ __noinline__ ExprVal gen_a64_vector(A64VectorOp op, int depth) {
        cur.pos+=2;
        ExprVal lhs=gen_assign(depth+1);
        if ((env->compile_flags & CF_NO_SSE) || !a64_vector(*env,env->types[lhs.type_id]))
            err_code=-102;

        // x3 addresses the first Q operand. UMLAL additionally takes two
        // D operands in memory, so preserve both addresses across nested calls.
        if (a64_vector_unary(op)) {
            a.mov_rr64(RCX,RAX);
        } else {
            a.push(RAX);
            if (!cur.match(TK_COMMA)) err_code=-102;
            ExprVal rhs=gen_assign(depth+1);
            if (op==VQ_UMLAL_2S) {
                a.push(RAX);
                if (!cur.match(TK_COMMA)) err_code=-102;
                ExprVal last=gen_assign(depth+1);
                if (!a64_vector_d(*env,env->types[rhs.type_id]) ||
                    !a64_vector_d(*env,env->types[last.type_id])) err_code=-102;
                a.pop(R11);
            } else if (!a64_vector(*env,env->types[rhs.type_id])) err_code=-102;
            a.pop(RCX);
        }
        int64_t shift=0;
        if (op==VQ_SHL_4S || op==VQ_SRI_4S || op==VQ_SHRN_2D || op==VQ_USHR_2D) {
            if (!cur.match(TK_COMMA)) err_code=-102;
            uint32_t start=cur.pos;
            skip_dead_expr(TK_RPAREN,TK_EOF);
            int lo=op==VQ_SHL_4S ? 0 : 1;
            int hi=op==VQ_USHR_2D ? 64 : 31+lo;
            if (try_eval_fast_const(start,cur.pos,shift)!=1 || shift<lo || shift>hi) {
                err_code=-102;
                shift=lo;
            }
        }
        if (!cur.match(TK_RPAREN)) err_code=-102;
        uint32_t result=lhs.type_id;
        unsigned width=16;
        if (a64_vector_narrows(op)) {
            width=8;
            if (!tu_lookup_typedef_tid(*env,cur.src,decl_fnv1a_cstr("uint32x2_t"),
                                       "uint32x2_t",sizeof("uint32x2_t")-1,result) ||
                !a64_vector_d(*env,env->types[result])) err_code=-102;
        }
        int32_t slot=alloc_stack(width,width);
        a.lea(R10,RBP,slot,width);
        a.a64_vector_op(op,unsigned(shift));
        a.mov_rr64(RAX,R10);
        return {result,false,0,0};
    }

    // Preserve the operand in RAX while evaluating dynamic order expressions.
    // Recognize both the GNU integer macros and C11 memory_order enumerators.
    __device__ __noinline__ unsigned gen_a64_order(int depth, uint8_t end=TK_RPAREN) {
        int64_t value;
        if (cur.kind()==TK_INT && cur.kind(1)==end) {
            value=cur.tok_val();
            ++cur.pos;
        } else {
            uint32_t start=a.pos;
            a.push(RAX);
            ExprVal order=gen_assign(depth+1);
            if (!ty_is_int(env->types[order.type_id])) err_code=-102;
            // Only discard the save and a single immediate move. Keep any
            // side effects, even if the expression ends in a constant.
            if (!a.try_get_single_imm(start+1,value)) {
                a.pop(RAX);
                return A64Rmw::SeqCst;
            }
            a.pos=start;
        }
        if (value<0 || value>A64Rmw::SeqCst) err_code=-102;
        return unsigned(value);
    }

    __device__ __noinline__ ExprVal emit_a64_rmw(unsigned tid, A64Rmw::Op op, unsigned flags) {
        if (env->compile_flags & CF_A64_V82) flags |= A64Rmw::Lse;
        a.asm_barrier();
        a.a64_rmw(op,env->types[tid].size,flags);
        a.asm_barrier();
        if (op==A64Rmw::Compare || op==A64Rmw::CasBool)
            return {TID_BOOL,false,0,0};
        if (env->types[tid].kind==TY_PTR) tid=tu_make_ptr(*env,env->types[tid].base);
        emit_cast(TID_U64,tid);
        return {tid,false,0,0};
    }

    // Function bodies are compiled after the entire declaration pass. A
    // later tag definition cannot make pointer arithmetic valid here.
    __device__ unsigned atomic_stride(const TypeRec& ptr) {
        const TypeRec& elem=env->types[ptr.base];
        // Forward enums have a provisional integer ABI even before their
        // definition. Builtin records such as va_list have no source tag.
        bool tag=ptr.base>=TID_FIRST_CUSTOM &&
                 (elem.kind==TY_STRUCT || elem.kind==TY_UNION || elem.kind==TY_ENUM);
        if (!elem.is_complete || !elem.size || elem.is_vla || elem.kind==TY_FUNC ||
            (tag && (!elem.definition_end || elem.definition_end>cur.pos))) {
            err_code=-102;
            return 0;
        }
        return elem.size;
    }

    // Scale ptrdiff_t once, before the exclusive loop. The address is still
    // saved on the stack, so RCX is available for strides above INT32_MAX.
    __device__ void emit_atomic_offset(const TypeRec& ptr, unsigned rhs) {
        if (!ty_is_int(env->types[rhs]) && !a64_wide_int(*env,env->types[rhs])) {
            err_code=-102;
            return;
        }
        unsigned stride=atomic_stride(ptr);
        emit_cast(rhs,TID_I64);
        if (stride>INT32_MAX) {
            a.mov_ri64(RCX,stride);
            a.imul_rr64(RAX,RCX);
        } else if (stride>1) a.imul_rri64(RAX,RAX,stride);
    }

    // For ++/-- the address arrives in RAX. For compound assignments
    // the caller already pushed the address before evaluating the RHS.
    __device__ __noinline__ ExprVal emit_atomic_update(unsigned tid, uint8_t token, bool post=false) {
        const TypeRec& t=env->types[tid];
        A64Rmw::Op op=A64Rmw::None;
        switch (token) {
            case TK_INC: case TK_ADD_ASSIGN: op=A64Rmw::Add; break;
            case TK_DEC: case TK_SUB_ASSIGN: op=A64Rmw::Sub; break;
            case TK_AND_ASSIGN: op=A64Rmw::And; break;
            case TK_OR_ASSIGN: op=A64Rmw::Or; break;
            case TK_XOR_ASSIGN: op=A64Rmw::Xor; break;
        }
        if (!op || !a64_atomic_scalar(t) || t.kind==TY_BOOL ||
            (t.kind==TY_PTR && op!=A64Rmw::Add && op!=A64Rmw::Sub)) {
            err_code=-102;
            return {TID_VOID,false,0,0};
        }
        if (token==TK_INC || token==TK_DEC) {
            a.mov_rr64(RCX,RAX);
            a.mov_ri64(RAX,t.kind==TY_PTR ? atomic_stride(t) : 1);
        } else a.pop(RCX);
        unsigned flags=A64Rmw::ordering(A64Rmw::SeqCst);
        if (!post) flags|=A64Rmw::ReturnNew;
        return emit_a64_rmw(tid,op,flags);
    }

    // GNU flag builtins always operate on the first byte, even for void*.
    __device__ __noinline__ ExprVal gen_a64_flag(bool clear, int depth) {
        cur.pos+=2;
        ExprVal ptr=gen_assign(depth+1);
        if (env->types[ty_decay(*env,ptr.type_id)].kind!=TY_PTR || !cur.match(TK_COMMA)) {
            err_code=-102;
            return {TID_VOID,false,0,0};
        }
        unsigned order=gen_a64_order(depth);
        if (!cur.match(TK_RPAREN)) err_code=-102;
        a.mov_rr64(RCX,RAX);
        a.mov_ri64(RAX,clear ? 0 : 1);
        if (!clear) return emit_a64_rmw(TID_BOOL,A64Rmw::Swap,A64Rmw::ordering(order));
        if (order!=A64Rmw::Relaxed && order!=A64Rmw::Release && order!=A64Rmw::SeqCst)
            err_code=-102;
        a.asm_barrier();
        a.a64_atomic(true,1,order==A64Rmw::Relaxed);
        a.asm_barrier();
        return {TID_VOID,false,0,0};
    }

    __device__ __noinline__ ExprVal gen_a64_rmw(A64Rmw rmw, int depth) {
        cur.pos += 2;
        ExprVal ptr = gen_assign(depth+1);
        unsigned pt = ty_decay(*env,ptr.type_id);
        unsigned tid = env->types[pt].kind==TY_PTR ? env->types[pt].base : TID_VOID;
        const TypeRec& t = env->types[tid];
        bool arithmetic = rmw.op<A64Rmw::Swap;
        bool offset = t.kind==TY_PTR && (rmw.op==A64Rmw::Add || rmw.op==A64Rmw::Sub);
        if (!a64_atomic_scalar(t) || (rmw.family==A64Rmw::C11 && !t.is_atomic) ||
            (arithmetic && (t.kind==TY_BOOL || (t.is_atomic && t.kind==TY_PTR && !offset))) ||
            !cur.match(TK_COMMA)) {
            err_code = -102;
            return {TID_VOID,false,0,0};
        }
        a.push(RAX);
        if (rmw.op>=A64Rmw::CasVal) {
            ExprVal expected = gen_assign(depth+1);
            unsigned et = ty_decay(*env,expected.type_id);
            if (rmw.op==A64Rmw::Compare) {
                if (env->types[et].kind!=TY_PTR || env->types[env->types[et].base].size!=t.size)
                    err_code = -102;
            } else emit_cast(et,tid);
            a.push(RAX);
            if (!cur.match(TK_COMMA)) err_code = -102;
        }
        ExprVal operand = gen_assign(depth+1);
        // GNU __atomic and __sync count bytes even for an _Atomic pointer.
        if (offset && rmw.family==A64Rmw::C11) emit_atomic_offset(t,operand.type_id);
        else emit_cast(ty_decay(*env,operand.type_id),tid);
        // Runtime orders use acquire/release. A strong CAS is also a
        // conforming implementation of a weak request. Evaluate every
        // argument once, including the weak flag and failure order.
        unsigned order = rmw.op==A64Rmw::Swap ? A64Rmw::Acquire : A64Rmw::SeqCst;
        unsigned failure = A64Rmw::Relaxed;
        if (rmw.family!=A64Rmw::Legacy) {
            if (!cur.match(TK_COMMA)) err_code = -102;
            if (rmw.op==A64Rmw::Compare) {
                a.push(RAX);
                gen_assign(depth+1); // weak
                if (!cur.match(TK_COMMA)) err_code = -102;
                order=gen_a64_order(depth,TK_COMMA);
                if (!cur.match(TK_COMMA)) err_code = -102;
                failure=gen_a64_order(depth);
                if (failure==A64Rmw::Release || failure==A64Rmw::AcqRel) err_code=-102;
                a.pop(RAX);
            } else order=gen_a64_order(depth);
        }
        if (!cur.match(TK_RPAREN)) err_code = -102;
        if (rmw.op>=A64Rmw::CasVal) a.pop(R10);
        a.pop(RCX);
        unsigned flags = A64Rmw::ordering(order,failure);
        if (rmw.after) flags |= A64Rmw::ReturnNew;
        return emit_a64_rmw(tid,rmw.op,flags);
    }
#endif

    // Fold large pure-constant integer-cast expressions `((int_type)(...))`
    // (e.g. Linux 7.4 GENMASK / GENMASK_ULL / BIT_TYPE) directly via ConstEval.
    __device__ __noinline__ bool try_fold_large_int_cast_paren(
        uint32_t s, uint32_t e, int64_t& out_cv, uint32_t& out_tid)
    {
        const uint32_t* dm = cur.ts->d_match;
        if (!dm || e <= s + 32u) return false;
        while (s + 1u < e && __ldg(cur.kinds + s) == TK_LPAREN && __ldg(dm + s) == e - 1u) {
            ++s; --e;
        }
        if (e <= s + 30u || __ldg(cur.kinds + s) != TK_LPAREN) return false;
        uint32_t crp = __ldg(dm + s);
        if (crp == UINT32_MAX || crp <= s + 1u || crp + 2u >= e ||
            __ldg(cur.kinds + crp + 1u) != TK_LPAREN || __ldg(dm + crp + 1u) != e - 1u) {
            return false;
        }
        uint32_t cast_tid = UINT32_MAX;
        uint32_t ts = s + 1u, te = crp;
        if (ts + 1u == te && __ldg(cur.kinds + ts) == TK_IDENT) {
            uint64_t th = cur.vals[ts];
            const char* tn = cur.src + cur.offs[ts];
            uint32_t tl = cur.lens[ts];
            if (find_local(th, tn, tl) < 0) {
                int32_t tsid = tu_find_sym(*env, cur.src, env->sym_hash, th, tn, tl);
                if (tsid >= 0 && env->syms[tsid].kind == SYM_TYPEDEF) {
                    uint32_t tid = env->syms[tsid].type_id;
                    const TypeRec& ct = env->types[tid];
                    if (ct.kind >= TY_BOOL && ct.kind <= TY_U64 && !ct.is_atomic) cast_tid = tid;
                }
            }
        } else {
            bool is_u = false, is_sig = false, is_b = false, is_c = false, is_s = false, is_i = false, ok_t = true;
            int n_long = 0;
            for (uint32_t q = ts; q < te; ++q) {
                uint8_t tk = __ldg(cur.kinds + q);
                if (tk == TK_UNSIGNED) is_u = true;
                else if (tk == TK_SIGNED) is_sig = true;
                else if (tk == TK_INT_KW) is_i = true;
                else if (tk == TK_CONST || tk == TK_VOLATILE) {}
                else if (tk == TK_BOOL) is_b = true;
                else if (tk == TK_CHAR_KW) is_c = true;
                else if (tk == TK_SHORT) is_s = true;
                else if (tk == TK_LONG) n_long++;
                else { ok_t = false; break; }
            }
            bool any_spec = is_u || is_sig || is_i || is_b || is_c || is_s || (n_long > 0);
            if (ok_t && any_spec && !(is_u && is_sig) && n_long <= 2 &&
                ((int)is_b + (int)is_c + (int)is_s + (n_long > 0 ? 1 : 0)) <= 1 &&
                !(is_b && (is_u || is_sig || is_i))) {
                if (is_b) cast_tid = TID_BOOL;
                else if (is_c) cast_tid = (is_u || (!is_sig && (env->compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8;
                else if (is_s) cast_tid = is_u ? TID_U16 : TID_I16;
                else if (n_long > 0) cast_tid = is_u ? TID_U64 : TID_I64;
                else cast_tid = is_u ? TID_U32 : TID_I32;
            }
        }
        if (cast_tid == UINT32_MAX) return false;
        int64_t cv = 0;
        if (!is_range_pure_const(s, e, cv)) return false;
        out_cv = cv;
        out_tid = cast_tid;
        return true;
    }

    __device__ __noinline__ ExprVal gen_primary(int depth) {
        if (expression_too_deep(depth)) return {TID_I32, false, 0, 0};
        uint8_t k = cur.kind();

        if (k == TK_INT) {
            uint64_t val = cur.tok_val();
            uint16_t fl  = cur.tok_flags();
            cur.pos++;
            a.mov_ri64(RAX, val);
            uint32_t tid = TID_I32;
            bool is_u = (fl & TF_UNSIGNED) != 0;
            bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
            if (is_l) tid = is_u ? TID_U64 : TID_I64;
            else if (is_u) tid = (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
            else if (val > 0x7FFFFFFFULL) tid = (val > 0xFFFFFFFFULL || !(fl & TF_HEX)) ? ((val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64) : TID_U32;
            return {tid, false, 0, 0};
        }
        if (k == TK_CHAR) {
            uint64_t val = cur.tok_val();
            uint32_t tid = (cur.tok_flags() & TF_WIDE) ? wchar_tid(*env) : TID_I32;
            cur.pos++;
            a.mov_ri64(RAX, val);
            return {tid, false, 0, 0};
        }
        if (k == TK_FLOAT) {
            uint64_t bits = cur.tok_val();
            uint16_t fl   = cur.tok_flags();
            cur.pos++;
            bool is_f32 = (fl & TF_FLOAT32) != 0;
            emit_float_imm(bits, is_f32);
            return {is_f32 ? TID_F32 : ((fl & TF_LDOUBLE) ? TID_F80 : TID_F64), false, 0, 0};
        }
        if (k == TK_STR) {
            uint32_t elem = string_tid(cur, *env);
            uint32_t slen = 0;
            uint32_t roff = emit_string_to_rodata(cur, *env, slen);
            a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
            return {tu_make_array(*env, elem, slen / env->types[elem].size, true), true, 0, 0};
        }
#ifdef GPUCC_ARCH_D_ONLY
        if ((env->compile_flags & CF_AARCH64) && k==TK_IDENT &&
            cur.tok_len()==24 && cur.kind(1)==TK_LPAREN) {
            uint64_t h=cur.tok_val();
            if (h==decl_fnv1a_cstr("__builtin_add_overflow_p")) k=TK_BUILTIN_ADD_OVF;
            if (h==decl_fnv1a_cstr("__builtin_sub_overflow_p")) k=TK_BUILTIN_SUB_OVF;
            if (h==decl_fnv1a_cstr("__builtin_mul_overflow_p")) k=TK_BUILTIN_MUL_OVF;
        }
#endif
        if (k == TK_IDENT) {
            uint64_t h = cur.tok_val();
            const char* nm = cur.tok_str();
            uint32_t nl = cur.tok_len();
#ifdef GPUCC_ARCH_D_ONLY
            if ((env->compile_flags & CF_AARCH64) && cur.kind(1) == TK_LPAREN) {
                if (nl>=13 && nm[0]=='_' && nm[1]=='_' && (nm[2]=='a' || nm[2]=='s' || nm[2]=='c')) {
                    auto rmw = A64Rmw::find(h);
                    if (rmw.op) return gen_a64_rmw(rmw,depth);
                    if (h==decl_fnv1a_cstr("__atomic_test_and_set")) return gen_a64_flag(false,depth);
                    if (h==decl_fnv1a_cstr("__atomic_clear")) return gen_a64_flag(true,depth);
                    if (h==decl_fnv1a_cstr("__sync_synchronize") ||
                        h==decl_fnv1a_cstr("__atomic_thread_fence") ||
                        h==decl_fnv1a_cstr("__atomic_signal_fence")) {
                        cur.pos+=2;
                        unsigned order = h==decl_fnv1a_cstr("__sync_synchronize")
                            ? A64Rmw::SeqCst : gen_a64_order(depth);
                        if (!cur.match(TK_RPAREN)) err_code=-102;
                        if (order!=A64Rmw::Relaxed) {
                            a.asm_barrier();
                            if (h!=decl_fnv1a_cstr("__atomic_signal_fence"))
                                a.a64_system(order<=A64Rmw::Acquire ? 0xd50339bf : 0xd5033bbf); // dmb ishld / ish
                        }
                        return {TID_VOID,false,0,0};
                    }
                }
                if (nl>=20 && nm[0]=='_' && nm[1]=='_' && nm[2]=='b') {
                    A64VectorOp op =
                        h==decl_fnv1a_cstr("__builtin_gpucc_add4s") ? VQ_ADD_4S :
                        h==decl_fnv1a_cstr("__builtin_gpucc_rev32") ? VQ_REV32_8H :
                        h==decl_fnv1a_cstr("__builtin_gpucc_shl4s") ? VQ_SHL_4S :
                        h==decl_fnv1a_cstr("__builtin_gpucc_sri4s") ? VQ_SRI_4S :
                        h==decl_fnv1a_cstr("__builtin_gpucc_trn1s") ? VQ_TRN1_4S :
                        h==decl_fnv1a_cstr("__builtin_gpucc_trn2s") ? VQ_TRN2_4S :
                        h==decl_fnv1a_cstr("__builtin_gpucc_add2d") ? VQ_ADD_2D :
                        h==decl_fnv1a_cstr("__builtin_gpucc_mul4s") ? VQ_MUL_4S :
                        h==decl_fnv1a_cstr("__builtin_gpucc_uzp1s") ? VQ_UZP1_4S :
                        h==decl_fnv1a_cstr("__builtin_gpucc_uzp2s") ? VQ_UZP2_4S :
                        h==decl_fnv1a_cstr("__builtin_gpucc_ushr2d") ? VQ_USHR_2D :
                        h==decl_fnv1a_cstr("__builtin_gpucc_xtn2d") ? VQ_XTN_2D :
                        h==decl_fnv1a_cstr("__builtin_gpucc_shrn2d") ? VQ_SHRN_2D :
                        h==decl_fnv1a_cstr("__builtin_gpucc_umlal2s") ? VQ_UMLAL_2S : VQ_EOR;
                    if (op!=VQ_EOR) return gen_a64_vector(op,depth);
                }
                if (h == decl_fnv1a_cstr("__builtin_gpucc_ld4q_u8") ||
                    h == decl_fnv1a_cstr("__builtin_gpucc_st4q_u8")) {
                    cur.pos += 2;
                    ExprVal bytes = gen_assign(depth + 1);
                    a.push(RAX);
                    if (!cur.match(TK_COMMA)) err_code = -102;
                    ExprVal vectors = gen_assign(depth + 1);
                    a.pop(R10);
                    const TypeRec& bp = env->types[bytes.type_id];
                    const TypeRec& vp = env->types[vectors.type_id];
                    if (!cur.match(TK_RPAREN) || bp.kind != TY_PTR || bp.base != TID_U8 ||
                        vp.kind != TY_PTR || a64_vector_count(*env, env->types[vp.base]) != 4)
                        err_code = -102;
                    a.a64_interleave(h == decl_fnv1a_cstr("__builtin_gpucc_st4q_u8"));
                    return {TID_VOID, false, 0, 0};
                }
                if (h == decl_fnv1a_cstr("__builtin_gpucc_pmull64")) {
                    if (!(env->compile_flags & CF_A64_CRYPTO)) err_code = -102;
                    cur.pos += 2;
                    ExprVal left = gen_assign(depth + 1);
                    a.push(RAX);
                    if (!cur.match(TK_COMMA)) err_code = -102;
                    ExprVal right = gen_assign(depth + 1);
                    a.push(RAX);
                    if (!cur.match(TK_COMMA)) err_code = -102;
                    ExprVal dest = gen_assign(depth + 1);
                    const TypeRec& dt = env->types[dest.type_id];
                    if (!cur.match(TK_RPAREN) || dt.kind != TY_PTR || !a64_vector(*env, env->types[dt.base]) ||
                        left.type_id != TID_U64 || right.type_id != TID_U64) err_code = -102;
                    a.mov_rr64(R10, RAX);
                    a.pop(R11);
                    a.pop(RAX);
                    a.a64_pmull();
                    return {TID_VOID, false, 0, 0};
                }
                if (h == decl_fnv1a_cstr("__builtin_counted_by_ref")) {
                    cur.pos += 2;
                    uint32_t tid = TID_VOIDPTR;
                    if (!counted_member(true, tid)) {
                        err_code = -102;
                        skip_dead_expr(TK_RPAREN, TK_EOF);
                    }
                    cur.match(TK_RPAREN);
                    return {tid, false, 0, 0};
                }
                if (nl>=24 && nm[0]=='_' && nm[1]=='_' && nm[2]=='b') {
                    int crc = h==decl_fnv1a_cstr("__builtin_aarch64_crc32b") ? 0 :
                              h==decl_fnv1a_cstr("__builtin_aarch64_crc32h") ? 1 :
                              h==decl_fnv1a_cstr("__builtin_aarch64_crc32w") ? 2 :
                              h==decl_fnv1a_cstr("__builtin_aarch64_crc32x") ? 3 :
                              h==decl_fnv1a_cstr("__builtin_aarch64_crc32cb") ? 4 :
                              h==decl_fnv1a_cstr("__builtin_aarch64_crc32ch") ? 5 :
                              h==decl_fnv1a_cstr("__builtin_aarch64_crc32cw") ? 6 :
                              h==decl_fnv1a_cstr("__builtin_aarch64_crc32cx") ? 7 : -1;
                    if (crc>=0) {
                        if (!(env->compile_flags & CF_A64_V82)) err_code=-102;
                        cur.pos+=2;
                        ExprVal seed=gen_assign(depth+1);
                        emit_cast(seed.type_id,TID_U32);
                        a.push(RAX);
                        if (!cur.match(TK_COMMA)) err_code=-102;
                        ExprVal v=gen_assign(depth+1);
                        unsigned size=crc&3;
                        emit_cast(v.type_id,size==3 ? TID_U64 : size==2 ? TID_U32 : size==1 ? TID_U16 : TID_U8);
                        if (!cur.match(TK_RPAREN)) err_code=-102;
                        a.pop(RCX);
                        a.a64_system(0x1ac84068 | crc<<10 | (size==3 ? 0x80000000u : 0u));
                        return {TID_U32,false,0,0};
                    }
                }
                // Classify binary32/64 from their integer representation.
                // No floating comparison means signaling NaNs stay quiet
                // and subnormals are independent of the FPCR flush mode.
                // glibc's sizeof dispatch also parses signbitl for a
                // float or double. Widening preserves the sign bit. Actual
                // long double expressions still require binary128 support.
                if (h==decl_fnv1a_cstr("__builtin_fpclassify")) return gen_fpclassify(depth);
                bool inf_sign=h==decl_fnv1a_cstr("__builtin_isinf_sign");
                bool inf=inf_sign || h==decl_fnv1a_cstr("__builtin_isinf");
                if (inf || h==decl_fnv1a_cstr("__builtin_signbitl") ||
                    h==decl_fnv1a_cstr("__builtin_signbit") || h==decl_fnv1a_cstr("__builtin_signbitf") ||
                    h==decl_fnv1a_cstr("__builtin_isnormal") || h==decl_fnv1a_cstr("__builtin_isfinite")) {
                    cur.pos+=2;
                    ExprVal v=gen_assign(depth+1);
                    unsigned kind=env->types[v.type_id].kind;
                    if (h==decl_fnv1a_cstr("__builtin_signbitf")) {
                        emit_cast(v.type_id,TID_F32);
                        kind=TY_F32;
                    }
                    if (!cur.match(TK_RPAREN) || (kind!=TY_F32 && kind!=TY_F64)) err_code=-102;
                    bool single=kind==TY_F32;
                    if (single) a.movd_rx(RAX,XMM0);
                    else a.movq_rx(RAX,XMM0);
                    if (inf) {
                        // Left-align both formats, then drop the sign bit.
                        // Requiring a zero fraction excludes all NaN payloads.
                        if (single) a.shl_i64(RAX,32);
                        if (inf_sign) {
                            a.mov_rr64(RCX,RAX);
                            a.sar_i64(RCX,63);
                            a.or_ri64(RCX,1);
                        }
                        a.shl_i64(RAX,1);
                        a.mov_ri64(R11,single ? 0xff00000000000000ULL : 0xffe0000000000000ULL);
                        a.cmp_rr64(RAX,R11);
                        a.setcc(CC_E,RAX);
                        if (inf_sign) a.imul_rr64(RAX,RCX);
                    } else if (h==decl_fnv1a_cstr("__builtin_isnormal") || h==decl_fnv1a_cstr("__builtin_isfinite")) {
                        int max_exp=single ? 255 : 2047;
                        bool normal=h==decl_fnv1a_cstr("__builtin_isnormal");
                        a.shr_i64(RAX,single ? 23 : 52);
                        a.and_ri64(RAX,max_exp);
                        if (normal) a.sub_ri64(RAX,1);
                        a.cmp_ri64(RAX,max_exp-normal);
                        a.setcc(CC_B,RAX);
                    } else a.shr_i64(RAX,single ? 31 : 63);
                    return {TID_I32,false,0,0};
                }
                if (h == decl_fnv1a_cstr("__builtin_aarch64_get_fpcr") ||
                    h == decl_fnv1a_cstr("__builtin_aarch64_set_fpcr")) {
                    bool get = h == decl_fnv1a_cstr("__builtin_aarch64_get_fpcr");
                    if (env->compile_flags & CF_NO_SSE) err_code = -105;
                    cur.pos += 2;
                    if (!get) {
                        ExprVal v = gen_assign(depth+1);
                        emit_cast(v.type_id,TID_U32);
                    }
                    if (!cur.match(TK_RPAREN)) err_code = -102;
                    a.asm_barrier();
                    a.a64_system(get ? 0xd53b4408 : 0xd51b4408); // mrs/msr FPCR,x8
                    a.asm_barrier();
                    return {get ? TID_U32 : TID_VOID, false, 0, 0};
                }
                A64Fp fn=A64Fp::find(h);
                ExprVal result{};
                if (fn.op && gen_a64_math(fn,depth,result)) return result;
            }
            if ((env->compile_flags & CF_AARCH64) && cur.kind(1) == TK_LPAREN &&
                (h == decl_fnv1a_cstr("__atomic_load_n") || h == decl_fnv1a_cstr("__atomic_store_n"))) {
                const bool store = h == decl_fnv1a_cstr("__atomic_store_n");
                cur.pos += 2;
                ExprVal ptr = gen_assign(depth + 1);
                uint32_t pt = ty_decay(*env, ptr.type_id);
                uint32_t tid = env->types[pt].kind == TY_PTR ? env->types[pt].base : TID_VOID;
                const TypeRec& t = env->types[tid];
                if (!a64_atomic_scalar(t) || !cur.match(TK_COMMA)) {
                    err_code = -102;
                    return {TID_VOID, false, 0, 0};
                }
                if (store) {
                    a.push(RAX);
                    ExprVal v = gen_assign(depth + 1);
                    emit_cast(ty_decay(*env, v.type_id), tid);
                    if (!cur.match(TK_COMMA)) err_code = -102;
                }
                unsigned order=gen_a64_order(depth);
                if (order==A64Rmw::AcqRel || (store ? order==A64Rmw::Consume || order==A64Rmw::Acquire
                                                    : order==A64Rmw::Release)) err_code=-102;
                if (!cur.match(TK_RPAREN)) err_code = -102;
                a.asm_barrier();
                if (store) a.pop(RCX);
                a.a64_atomic(store, t.size, order==A64Rmw::Relaxed);
                if (!store && !t.is_unsigned && t.kind != TY_PTR) emit_cast(TID_U64, tid);
                a.asm_barrier();
                return {store ? TID_VOID : tid, false, 0, 0};
            }
#endif
            if (h == decl_fnv1a_cstr("__builtin_strcmp") && nl == 16u && cur.kind(1) == TK_LPAREN &&
                dev_streq_cstr(nm, 16u, "__builtin_strcmp")) {
                TokCursor sc_cur = cur;
                int64_t cmp_v = 0;
                if (try_parse_builtin_strcmp_dev(sc_cur, cmp_v)) {
                    cur.pos = sc_cur.pos;
                    a.mov_ri64(RAX, (uint64_t)cmp_v);
                    return {TID_I32, false, 0, 0};
                }
                cur.pos++; // consume '__builtin_strcmp', leaving '(' for gen_call
                int32_t sid = find_or_add_extern_func("strcmp", 6u, TID_I32);
                if (sid >= 0) return gen_call(env->syms[sid].type_id, sid, depth + 1);
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                return {TID_I32, false, 0, 0};
            }
            // Compare the operand with itself once. Unordered means NaN.
            if (h == decl_fnv1a_cstr("__builtin_isnan") && cur.kind(1) == TK_LPAREN &&
                dev_streq_cstr(nm, nl, "__builtin_isnan")) {
                cur.pos += 2;
                ExprVal v = gen_assign(depth + 1);
                cur.match(TK_RPAREN);
                if (ty_is_half(env->types[v.type_id])) { emit_cast(v.type_id,TID_F32); v.type_id=TID_F32; }
                if (env->types[v.type_id].kind == TY_F32) a.ucomiss(XMM0, XMM0);
                else a.ucomisd(XMM0, XMM0);
                a.setcc(CC_P, RAX);
                return {TID_I32, false, 0, 0};
            }
            // C99 __func__ / __FUNCTION__ / __PRETTY_FUNCTION__ (hash-filtered: 0 d_src reads for 99.9% of idents!)
            constexpr uint64_t H_FUNC   = decl_fnv1a_cstr("__func__");
            constexpr uint64_t H_FN     = decl_fnv1a_cstr("__FUNCTION__");
            constexpr uint64_t H_PFN    = decl_fnv1a_cstr("__PRETTY_FUNCTION__");
            if ((h == H_FUNC && nl == 8 && dev_streq_cstr(nm, 8, "__func__")) ||
                (h == H_FN && nl == 12 && dev_streq_cstr(nm, 12, "__FUNCTION__")) ||
                (h == H_PFN && nl == 19 && dev_streq_cstr(nm, 19, "__PRETTY_FUNCTION__"))) {
                cur.pos++;
                const SymRec& fs = env->syms[func_sym_id];
                const char* fnm_p = tu_str_ptr(*env, cur.ts->d_src, fs.name_off);
                uint32_t roff = tu_alloc_rodata(*env, fs.name_len + 1, 1);
                for (uint32_t i = 0; i < fs.name_len && roff + i < env->rodata_cap; i++)
                    env->rodata[roff + i] = (uint8_t)fnm_p[i];
                if (roff + fs.name_len < env->rodata_cap) env->rodata[roff + fs.name_len] = 0;
                a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
                return {tu_make_array(*env, (env->compile_flags & CF_UNSIGNED_CHAR) ? TID_U8 : TID_I8, fs.name_len + 1, true), true, 0, 0};
            }
            cur.pos++;

            int32_t li = find_local(h, nm, nl);
            if (li >= 0) {
                const LocalVar& lv = sc->locals[li];
                if (lv.kind == 3) { // local enumval
                    a.mov_ri64(RAX, (uint64_t)lv.enum_val);
                    return {lv.type_id ? lv.type_id : TID_I32, false, 0, 0};
                }
                if (lv.kind == 4) { // VLA
                    a.mov_rm64(RAX, RBP, lv.rbp_off);
                    return {lv.type_id, true, 0, 0};
                }
                if (lv.kind == 5) { // local extern function (__compiletime_assert_*)
                    if (cur.kind() == TK_LPAREN) {
                        return gen_call(lv.type_id, (int32_t)lv.rbp_off, depth + 1);
                    }
                    emit_sym_addr(RAX, (uint32_t)lv.rbp_off);
                    return {lv.type_id, false, 0, 0};
                }
                if (lv.kind == 1) { // static local
                    emit_sym_addr(RAX, (uint32_t)lv.rbp_off);
                    if (env->types[lv.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[lv.type_id]) && env->types[lv.type_id].kind != TY_VA_LIST) {
                        emit_load(lv.type_id, RAX, 0);
                    }
                    return {lv.type_id, true, 0, 0};
                }
                // Stack local
                if (env->types[lv.type_id].kind == TY_ARRAY || ty_is_agg(env->types[lv.type_id]) || env->types[lv.type_id].kind == TY_VA_LIST) {
                    uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8;
                    a.lea(RAX, RBP, lv.rbp_off, lsz);
                } else {
                    emit_load(lv.type_id, RBP, lv.rbp_off);
                }
                return {lv.type_id, true, 0, 0};
            }

            uint64_t pt_sym0 = prof ? clock64() : 0ULL;
            int32_t sid = find_global_sym_cached(h, nm, nl);
            if (prof) { prof->clk_sym += (clock64() - pt_sym0); prof->cnt_sym++; }
            if (sid >= 0) {
                const SymRec& sr = env->syms[sid];
                if (sr.kind == SYM_ENUMVAL) {
                    a.mov_ri64(RAX, (uint64_t)sr.val);
                    return {TID_I32, false, 0, 0};
                }
                if (sr.kind == SYM_FUNC) {
                    // Direct call fast-path if followed immediately by '('!
                    if (cur.kind() == TK_LPAREN) {
                        return gen_call(sr.type_id, sid, depth + 1);
                    }
                    emit_sym_addr(RAX, (uint32_t)sid);
                    return {sr.type_id, false, 0, 0};
                }
                // Global register variable (e.g. `register unsigned long current_stack_pointer asm("rsp");`)
                if (sr.section == SEC_REGVAR) {
                    uint8_t rr = RSP;
                    if (sr.asm_name_len > 0) {
                        const char* rn = tu_str_ptr(*env, cur.src, sr.asm_name_off);
                        uint32_t rl = sr.asm_name_len;
                        if (rl > 0 && rn[0] == '%') { rn++; rl--; }
#ifdef GPUCC_ARCH_D_ONLY
                        if ((env->compile_flags & CF_AARCH64) && dev_streq_cstr(rn, rl, "sp")) {
                            a.a64_system(0x910003e8u); // mov x8, sp
                            return {sr.type_id, false, 0, 0};
                        }
#endif
                        if (dev_streq_cstr(rn, rl, "rsp") || dev_streq_cstr(rn, rl, "esp")) rr = RSP;
                        else if (dev_streq_cstr(rn, rl, "rbp") || dev_streq_cstr(rn, rl, "ebp")) rr = RBP;
                        else if (dev_streq_cstr(rn, rl, "rbx") || dev_streq_cstr(rn, rl, "ebx")) rr = RBX;
                    }
                    a.mov_rr64(RAX, rr);
                    return {sr.type_id, false, 0, 0};
                }
                // Global variable
                emit_sym_addr(RAX, (uint32_t)sid);
                if (env->types[sr.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[sr.type_id]) && env->types[sr.type_id].kind != TY_VA_LIST) {
                    emit_load(sr.type_id, RAX, 0);
                }
                return {sr.type_id, true, 0, 0};
            }

            // Implicit external function call (C89/legacy compatibility)
            if (cur.kind() == TK_LPAREN) {
                if (env->compile_flags & CF_ERR_IMPLICIT) {
                    err_code = -106;
                    cur.skip_balanced(TK_LPAREN,TK_RPAREN);
                    return {TID_I32,false,0,0};
                }
                SymRec sr{};
                sr.name_hash = h; sr.name_off = tag_cur_off(cur.ts->d_off[cur.pos - 1]); sr.name_len = nl;
                TypeRec ft{}; ft.kind = TY_FUNC; ft.base = TID_I32; ft.is_complete = 1; ft.size = 8; ft.align = 8;
                sr.type_id = tu_alloc_type(*env, ft);
                sr.kind = SYM_FUNC; sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
                sid = tu_add_sym(*env, env->sym_hash, sr);
                return gen_call(sr.type_id, sid, depth + 1);
            }
            a.mov_ri64(RAX, 0);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_LPAREN) {
            // GNU statement expression `({ ... })` (cold -> __noinline__!)
            if (cur.kind(1) == TK_LBRACE) return gen_primary_stmt_expr(depth);
            // Compound literal `(Type){ ... }`: O(1) pre-filter via d_match so 99.99% of `(` skip is_type_start!
            uint32_t rp_m = cur.ts->d_match ? __ldg(cur.ts->d_match + cur.pos) : UINT32_MAX;
            if (rp_m == UINT32_MAX || (rp_m + 1 < cur.end && __ldg(cur.kinds + rp_m + 1) == TK_LBRACE)) {
                ExprVal clv{};
                if (try_gen_primary_complit(depth, clv)) return clv;
            }
            // O(1) Memo shortcut for pure compile-time boolean parenthesized expressions (e.g. Linux REQUIRED_MASK_BIT_SET!)
            if (rp_m != UINT32_MAX && rp_m < cur.end && rp_m > cur.pos + 16u) {
                const ConstMemoEntry& m1 = sc->const_memo[memo_idx(cur.pos, rp_m + 1u)];
                if (m1.epoch == const_memo_epoch && m1.s == cur.pos && m1.e == rp_m + 1u &&
                    m1.status == 1u && m1.is_bool_expr == 1u) {
                    a.mov_ri32(RAX, (uint32_t)m1.val);
                    cur.pos = rp_m + 1u;
                    return {TID_I32, false, 0, 0};
                }
                const ConstMemoEntry& m2 = sc->const_memo[memo_idx(cur.pos + 1u, rp_m)];
                if (m2.epoch == const_memo_epoch && m2.s == cur.pos + 1u && m2.e == rp_m &&
                    m2.status == 1u && m2.is_bool_expr == 1u) {
                    a.mov_ri32(RAX, (uint32_t)m2.val);
                    cur.pos = rp_m + 1u;
                    return {TID_I32, false, 0, 0};
                }
            }
            // Fold large pure-constant integer-cast expressions `((int_type)(...))`
            // (e.g. Linux 7.4 GENMASK / BIT_TYPE) directly into a single mov immediate.
            if (rp_m != UINT32_MAX && rp_m < cur.end && rp_m > cur.pos + 32u) {
                int64_t cv = 0;
                uint32_t cast_tid = UINT32_MAX;
                if (try_fold_large_int_cast_paren(cur.pos, rp_m + 1u, cv, cast_tid)) {
                    a.mov_ri64(RAX, (uint64_t)cv);
                    cur.pos = rp_m + 1u;
                    return {cast_tid, false, 0, 0};
                }
            }
            // Peel redundant nested parentheses `((((expr))))` in 0 recursive calls
            uint32_t peeled = 1;
            cur.pos++;
            if (cur.ts->d_match && rp_m != UINT32_MAX) {
                uint32_t cur_rp = rp_m;
                while (cur.kind() == TK_LPAREN && cur.kind(1) != TK_LBRACE) {
                    uint32_t inner_rp = __ldg(cur.ts->d_match + cur.pos);
                    if (inner_rp + 1 == cur_rp) {
                        cur.pos++;
                        cur_rp = inner_rp;
                        peeled++;
                    } else break;
                }
            }
            // Zero-recursion fast-path for parenthesized integer literal `(28)`!
            if (cur.kind() == TK_INT && cur.kind(1) == TK_RPAREN) {
                uint64_t val = cur.tok_val();
                uint16_t fl  = cur.tok_flags();
                uint32_t tid = TID_I32;
                bool is_u = (fl & TF_UNSIGNED) != 0;
                bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
                if (is_l) tid = is_u ? TID_U64 : TID_I64;
                else if (is_u) tid = (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
                else if (val > 0x7FFFFFFFULL) tid = (val > 0xFFFFFFFFULL || !(fl & TF_HEX)) ? ((val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64) : TID_U32;
                if ((tid == TID_I32 || tid == TID_U32) && val <= 0xFFFFFFFFULL) a.mov_ri32(RAX, (uint32_t)val);
                else a.mov_ri64(RAX, val);
                cur.pos += 1 + peeled;
                return {tid, false, 0, 0};
            }
            ExprVal v = gen_expr(depth + 1);
            for (uint32_t pi = 0; pi < peeled; pi++) cur.match(TK_RPAREN);
            return v;
        }

        // Cold compiler builtins -> separated into __noinline__ helper so gen_primary fits in L1 I-cache!
        return gen_primary_builtin(k, depth);
    }

    __device__ __noinline__ ExprVal gen_primary_stmt_expr(int depth) {
        cur.pos += 2;
        push_scope();
        bool saved_term = stmt_terminated;
        ExprVal last = {TID_VOID, false, 0, 0};
        while (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
            uint32_t before = cur.pos;
            if (cur.kind() == TK_SEMI) { cur.pos++; continue; }
            while (cur.kind() == TK_IDENT && cur.kind(1) == TK_COLON) {
                uint64_t lh = cur.tok_val();
                uint32_t lo_raw = cur.tok_off(), ll = cur.tok_len();
                uint32_t lo = tag_cur_off(lo_raw);
                bool dup_lbl = false;
                for (uint32_t li = 0; li < num_labels; li++) {
                    if (sc->labels[li].inline_id == cur_inline_id && sc->labels[li].hash == lh && sc->labels[li].len == ll &&
                        dev_streq(tu_str_ptr(*env, cur.src, sc->labels[li].off), sc->labels[li].len, cur.src + lo_raw, ll)) {
                        dup_lbl = true; break;
                    }
                }
                if (num_labels < FC_MAX_LABELS) sc->labels[num_labels++] = {lh, lo, ll, a.pos, cur_inline_id};
                if (!dup_lbl) a.clabel(lo, ll, cur_inline_id);
                cur.pos += 2;
            }
            if (cur.kind() == TK_RBRACE || cur.kind() == TK_EOF) break;
            if (cur.kind() == TK_SEMI) { cur.pos++; continue; }
            if (is_local_or_global_type_start()) {
                gen_local_decl(depth + 1);
            } else {
                bool is_ctrl = (cur.kind() == TK_IF || cur.kind() == TK_WHILE || cur.kind() == TK_FOR ||
                                cur.kind() == TK_DO || cur.kind() == TK_SWITCH || cur.kind() == TK_RETURN ||
                                cur.kind() == TK_GOTO || cur.kind() == TK_BREAK || cur.kind() == TK_CONTINUE ||
                                cur.kind() == TK_LBRACE || cur.kind() == TK_ASM || cur.kind() == TK_STATIC_ASSERT);
                if (is_ctrl) gen_stmt(depth + 1);
                else { last = gen_expr(depth + 1); cur.match(TK_SEMI); }
            }
            if (cur.pos == before) cur.pos++;
        }
        if (scope_depth > 0 && !stmt_terminated && has_cleanup_in(sc->scope_base[scope_depth - 1])) {
            uint32_t ldt = ty_decay(*env, last.type_id);
            bool lf = ty_is_float(env->types[ldt]);
            int32_t ctmp = alloc_stack(8, 8);
            if (lf) a.movsd_mx(RBP, ctmp, XMM0); else a.mov_mr64(RBP, ctmp, RAX);
            pop_scope(true, false);
            if (lf) a.movsd_xm(XMM0, RBP, ctmp); else a.mov_rm64(RAX, RBP, ctmp);
        } else {
            bool keep_agg = (last.type_id < env->max_types) &&
                            (ty_is_agg(env->types[last.type_id]) || env->types[last.type_id].kind == TY_ARRAY);
            pop_scope(false, !keep_agg);
        }
        stmt_terminated = saved_term;
        cur.match(TK_RBRACE);
        cur.match(TK_RPAREN);
        return last;
    }

    __device__ __noinline__ bool try_gen_primary_complit(int depth, ExprVal& out) {
        TokCursor probe{cur.ts, cur.pos + 1, cur.end};
        LocalTypedefTable lt_p = get_ltabs();
        if (!is_type_start(probe, *env, &lt_p)) return false;
        uint32_t save_p = cur.pos;
        cur.pos++;
        uint32_t tid = parse_type_name(cur, *env, 0, &lt_p);
        if (cur.kind() == TK_RPAREN && cur.kind(1) == TK_LBRACE) {
            cur.pos++; // consume ')'
            if (env->types[tid].kind == TY_ARRAY && !env->types[tid].is_complete) {
                uint32_t cnt = count_init_array_len(cur, *env);
                tid = tu_make_array(*env, env->types[tid].base, cnt, true);
            }
            int32_t slot = alloc_stack(env->types[tid].size, env->types[tid].align);
            gen_local_init(tid, slot, false, depth + 1);
            if (ty_is_agg(env->types[tid]) || env->types[tid].kind == TY_ARRAY) a.lea(RAX, RBP, slot, env->types[tid].size ? env->types[tid].size : 8);
            else emit_load(tid, RBP, slot);
            out = {tid, true, 0, 0};
            return true;
        }
        cur.pos = save_p;
        return false;
    }

    __device__ __noinline__ ExprVal gen_primary_builtin(uint8_t k, int depth) {
        // ---- Compiler Builtins (va_start, va_arg, va_end, va_copy, offsetof, expect, bswap, clz, ctz, popcount) ----
        if (k == TK_BUILTIN_VA_START) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal ap = gen_assign(depth + 1); // evaluates va_list address (decays to ptr!) in RAX
            (void)ap;
            cur.match(TK_COMMA);
            // Skip `last` parameter expression without clobbering RAX!
            int pd = 0;
            while (cur.pos < cur.end) {
                uint8_t tk = cur.kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                cur.pos++;
            }
            cur.match(TK_RPAREN);
            if (env->compile_flags & CF_AARCH64) {
                // __stack, __gr_top, __vr_top, __gr_offs, __vr_offs.
                a.lea(RCX, RBP, va_overflow_off);
                a.mov_mr64(RAX, 0, RCX);
                // Mark the full area address-taken before forming its end
                // pointers. Otherwise regalloc can promote individual saves.
                a.lea(RCX, RBP, rsa_rbp_off, (env->compile_flags & CF_NO_SSE) ? 64 : 192);
                a.add_ri64(RCX, 64);
                a.mov_mr64(RAX, 8, RCX);
                if (!(env->compile_flags & CF_NO_SSE)) a.add_ri64(RCX, 128);
                a.mov_mr64(RAX, 16, RCX);
                a.mov_ri32(RCX, va_gp_start - 64);
                a.mov_mr32(RAX, 24, RCX);
                a.mov_ri32(RCX, (env->compile_flags & CF_NO_SSE) ? 0 : va_fp_start - 128);
                a.mov_mr32(RAX, 28, RCX);
                return {TID_VOID, false, 0, 0};
            }
            // SysV va_list layout: { uint32 gp_offset; uint32 fp_offset; void* overflow_arg_area; void* reg_save_area; }
            a.mov_ri32(RCX, va_gp_start);
            a.mov_mr32(RAX, 0, RCX);
            a.mov_ri32(RCX, va_fp_start);
            a.mov_mr32(RAX, 4, RCX);
            a.lea(RCX, RBP, va_overflow_off);
            a.mov_mr64(RAX, 8, RCX);
            a.lea(RCX, RBP, rsa_rbp_off, 176u);
            a.mov_mr64(RAX, 16, RCX);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_VA_END) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_VA_COPY) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1); // dst ptr in RAX
            a.push(RAX);
            cur.match(TK_COMMA);
            gen_assign(depth + 1); // src ptr in RAX
            a.pop(RCX);            // dst in RCX
            for (int off = 0; off < env->types[TID_VA_LIST].size; off += 8) {
                a.mov_rm64(RDX, RAX, off);
                a.mov_mr64(RCX, off, RDX);
            }
            cur.match(TK_RPAREN);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_VA_ARG) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1); // ap pointer in RAX
            a.push(RAX);
            cur.match(TK_COMMA);
            uint32_t vtid = parse_type_name(cur, *env, 0);
            cur.match(TK_RPAREN);
            a.pop(R10); // ap pointer in R10

            const TypeRec& vt = env->types[vtid];
            if (env->compile_flags & CF_AARCH64) {
                if (!a64_abi_type(*env, vtid) || vt.kind == TY_VOID) {
                    err_code = -101;
                    return {vtid, false, 0, 0};
                }
                unsigned nq = a64_simd_count(*env, vt);
                bool fp = ty_is_float(vt) || nq, indirect = a64_indirect_struct(*env, vt);
                int step = indirect ? 8 : (vt.size + 7u) & ~7u;
                int slot = fp ? 28 : 24;
                // A negative signed offset counts back from the register
                // save area's end. An aggregate must fit in its entirety.
                a.movsxd_rm(RCX, R10, slot);
                a.cmp_ri32(RCX, 0);
                uint32_t exhausted = a.jcc_rel32(CC_GE);
                if (a64_wide_int(*env,vt)) {
                    a.add_ri64(RCX,15);
                    a.and_ri64(RCX,-16);
                }
                a.lea(R11, RCX, nq ? 16*nq : ty_is_float(vt) ? 16 : step);
                a.mov_mr32(R10, slot, R11);
                a.cmp_ri32(R11, 0);
                uint32_t spill = a.jcc_rel32(CC_G);
                a.mov_rm64(RDX, R10, fp ? 16 : 8);
                a.add_rr64(RDX, RCX);
                if (nq && vt.size!=16*nq) {
                    // FP register saves have a 16-byte stride. Repack
                    // the low lane of each register into a C object.
                    int32_t dest=alloc_stack(vt.size,vt.align);
                    unsigned width=vt.size/nq;
                    for (unsigned j=0; j<nq; ++j) {
                        if (width==4) {
                            a.mov_rm32(RAX,RDX,16*j);
                            a.mov_mr32(RBP,dest+4*j,RAX);
                        } else {
                            a.mov_rm64(RAX,RDX,16*j);
                            a.mov_mr64(RBP,dest+8*j,RAX);
                        }
                    }
                    a.lea(RDX,RBP,dest,vt.size);
                }
                uint32_t load = a.jmp_rel32();
                a.patch_branch(exhausted, a.pos);
                a.patch_branch(spill, a.pos);
                a.mov_rm64(RDX, R10, 0);
                if ((nq && vt.size==16*nq) || a64_wide_int(*env,vt)) {
                    a.add_ri64(RDX, 15);
                    a.and_ri64(RDX, -16);
                }
                a.lea(RCX, RDX, step);
                a.mov_mr64(R10, 0, RCX);
                a.patch_branch(load, a.pos);
                if (indirect) a.mov_rm64(RAX, RDX, 0);
                else if (ty_is_agg(vt)) a.mov_rr64(RAX, RDX);
                else emit_load(vtid, RDX, 0);
            } else if (ty_is_float(vt)) {
                // Check fp_offset ([R10+4]) <= 160
                a.mov_rm32(RCX, R10, 4);
                a.cmp_ri32(RCX, 160);
                uint32_t j_ovf = a.jcc_rel32(CC_A);
                a.mov_rm64(RDX, R10, 16); // reg_save_area
                a.add_rr64(RDX, RCX);
                a.add_ri64(RCX, 16);
                a.mov_mr32(R10, 4, RCX);
                uint32_t j_load = a.jmp_rel32();
                a.patch_branch(j_ovf, a.pos);
                a.mov_rm64(RDX, R10, 8);  // overflow_arg_area
                a.lea(RCX, RDX, 8);
                a.mov_mr64(R10, 8, RCX);
                a.patch_branch(j_load, a.pos);
                emit_load(vtid, RDX, 0);
            } else if (!ty_is_agg(vt)) {
                // Integer/pointer: check gp_offset ([R10+0]) <= 40
                a.mov_rm32(RCX, R10, 0);
                a.cmp_ri32(RCX, 40);
                uint32_t j_ovf = a.jcc_rel32(CC_A);
                a.mov_rm64(RDX, R10, 16); // reg_save_area
                a.add_rr64(RDX, RCX);
                a.add_ri64(RCX, 8);
                a.mov_mr32(R10, 0, RCX);
                uint32_t j_load = a.jmp_rel32();
                a.patch_branch(j_ovf, a.pos);
                a.mov_rm64(RDX, R10, 8);
                a.lea(RCX, RDX, 8);
                a.mov_mr64(R10, 8, RCX);
                a.patch_branch(j_load, a.pos);
                emit_load(vtid, RDX, 0);
            } else {
                // Aggregate via overflow_arg_area (rounded to 8B)
                uint32_t step = (vt.size + 7u) & ~7u;
                a.mov_rm64(RAX, R10, 8);
                a.lea(RCX, RAX, (int32_t)step);
                a.mov_mr64(R10, 8, RCX);
            }
            return {vtid, false, 0, 0};
        }
        if (k == TK_BUILTIN_OFFSETOF) {
            cur.pos++;
            cur.match(TK_LPAREN);
            LocalTypedefTable lt = get_ltabs();
            uint32_t cur_tid = parse_type_name(cur, *env, 0, &lt);
            cur.match(TK_COMMA);
            uint64_t const_off = 0;
            bool has_dyn = false;
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
                if (cur.kind() == TK_DOT) cur.pos++;
                if (cur.kind() == TK_IDENT) {
                    FieldRec f{}; uint32_t ex = 0;
                    if (tu_find_field(*env, cur.ts->d_src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex)) {
                        const_off += (uint64_t)(f.offset + ex);
                        cur_tid = f.type_id;
                    }
                    cur.pos++;
                } else if (cur.kind() == TK_LBRACK) {
                    cur.pos++;
                    uint32_t elem_sz = 1;
                    if (env->types[cur_tid].kind == TY_ARRAY) {
                        cur_tid = env->types[cur_tid].base;
                        elem_sz = env->types[cur_tid].size;
                    }
                    uint32_t idx_s = cur.pos, idx_e = idx_s;
                    {
                        int bd = 1;
                        while (idx_e < cur.end && bd > 0) {
                            uint8_t tk = cur.kinds[idx_e];
                            if (tk == TK_LBRACK) bd++;
                            else if (tk == TK_RBRACK) { bd--; if (bd == 0) break; }
                            idx_e++;
                        }
                    }
                    int64_t cidx = 0;
                    if (is_range_pure_const(idx_s, idx_e, cidx)) {
                        const_off += (uint64_t)(cidx * (int64_t)elem_sz);
                        cur.pos = (idx_e < cur.end) ? (idx_e + 1) : idx_e;
                    } else {
                        if (has_dyn) a.push(RAX);
                        ExprVal iv = gen_expr(depth + 1);
                        cur.match(TK_RBRACK);
                        emit_cast(iv.type_id, TID_U64);
                        if (elem_sz == 0) a.mov_ri64(RAX, 0);
                        else if (elem_sz > 1) a.imul_rri64(RAX, RAX, (int32_t)elem_sz);
                        if (has_dyn) {
                            a.pop(RCX);
                            a.add_rr64(RAX, RCX);
                        }
                        has_dyn = true;
                    }
                } else break;
            }
            cur.match(TK_RPAREN);
            if (!has_dyn) {
                a.mov_ri64(RAX, const_off);
            } else if (const_off != 0) {
                if (const_off <= 0x7FFFFFFFULL) a.add_ri64(RAX, (int32_t)const_off);
                else { a.mov_ri64(RCX, const_off); a.add_rr64(RAX, RCX); }
            }
            return {TID_U64, false, 0, 0};
        }
        if (k == TK_BUILTIN_EXPECT) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal v = gen_assign(depth + 1);
            if (cur.match(TK_COMMA)) {
                a.push(RAX);
                gen_assign(depth + 1);
                a.pop(RAX);
            }
            cur.match(TK_RPAREN);
            return v;
        }
        if (k == TK_BUILTIN_CONSTANT_P) {
            cur.pos++;
            int64_t is_c = 0;
            if (cur.kind() == TK_LPAREN) {
                uint32_t arg_s = cur.pos + 1;
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                uint32_t arg_e = (cur.pos > arg_s) ? (cur.pos - 1) : arg_s;
                int64_t dummy = 0;
                if (is_range_pure_const(arg_s, arg_e, dummy)) is_c = 1;
            }
            a.mov_ri64(RAX, (uint64_t)is_c);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_CHOOSE_EXPR) {
            cur.pos++; cur.match(TK_LPAREN);
            int64_t cond = parse_const_expr(cur, *env, 0);
            cur.match(TK_COMMA);
            ExprVal res{TID_I32, false, 0, 0};
            if (cond) {
                res = gen_assign(depth + 1);
                cur.match(TK_COMMA);
                skip_dead_expr(TK_RPAREN);
            } else {
                skip_dead_expr(TK_COMMA, TK_RPAREN);
                cur.match(TK_COMMA);
                res = gen_assign(depth + 1);
            }
            cur.match(TK_RPAREN);
            return res;
        }
        if (k == TK_BUILTIN_TYPES_COMPAT) {
            cur.pos++; cur.match(TK_LPAREN);
            LocalTypedefTable lt = get_ltabs();
            uint32_t t1 = parse_type_name(cur, *env, 0, &lt);
            cur.match(TK_COMMA);
            uint32_t t2 = parse_type_name(cur, *env, 0, &lt);
            cur.match(TK_RPAREN);
            a.mov_ri64(RAX, ty_are_compatible(*env, t1, t2) ? 1ULL : 0ULL);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_GENERIC) {
            cur.pos++; cur.match(TK_LPAREN);
            // Dry-run controlling expression to get its exact decayed type with zero emitted code!
            uint32_t save_a = a.pos, save_r = a.num_relocs;
            bool save_ov = a.overflow;
            ExprVal ctrl = gen_assign(depth + 1);
            a.pos = save_a; a.num_relocs = save_r; a.overflow = save_ov;
            uint32_t ctrl_tid = ty_decay(*env, ctrl.type_id);
            cur.match(TK_COMMA);

            uint32_t matched_pos = UINT32_MAX, default_pos = UINT32_MAX;
            LocalTypedefTable lt = get_ltabs();
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
                bool is_def = cur.match(TK_DEFAULT);
                uint32_t cand_tid = TID_VOID;
                if (!is_def) cand_tid = parse_type_name(cur, *env, 0, &lt);
                cur.match(TK_COLON);
                uint32_t expr_pos = cur.pos;
                if (is_def) { default_pos = expr_pos; }
                else if (matched_pos == UINT32_MAX && ty_are_compatible(*env, ctrl_tid, cand_tid)) {
                    matched_pos = expr_pos;
                }
                skip_dead_expr(TK_COMMA, TK_RPAREN);
                if (!cur.match(TK_COMMA)) break;
            }
            cur.match(TK_RPAREN);
            uint32_t after_generic = cur.pos;
            uint32_t pick = (matched_pos != UINT32_MAX) ? matched_pos : default_pos;
            ExprVal res{TID_I32, false, 0, 0};
            if (pick != UINT32_MAX) {
                cur.pos = pick;
                res = gen_assign(depth + 1);
            }
            cur.pos = after_generic;
            return res;
        }
        if (k == TK_BUILTIN_UNREACHABLE) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            // Keep a terminator in ARM64 IR for the return-path check,
            // including in a switch default or do-while macro.
            if (env->compile_flags & CF_AARCH64) a.ud2();
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_TRAP) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            a.ud2();
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_PREFETCH) {
#ifdef GPUCC_ARCH_D_ONLY
            if (env->compile_flags & CF_AARCH64) {
                ++cur.pos;
                if (!cur.match(TK_LPAREN)) err_code = -102;
                // The address expression may have side effects even if the
                // processor treats the hint as a no-op.
                ExprVal address = gen_assign(depth + 1);
                bool ok = env->types[ty_decay(*env, address.type_id)].kind == TY_PTR;
                int64_t rw = 0, locality = 3;
                for (int i = 0; i < 2 && cur.match(TK_COMMA); ++i) {
                    uint32_t next = 0, tid = 0;
                    int64_t v = 0;
                    if (!try_peek_imm_leaf(next, v, tid) || !ty_is_int(env->types[tid]) ||
                        v < 0 || v > (i ? 3 : 1)) {
                        ok = false;
                        break;
                    }
                    cur.pos = next;
                    if (i) locality = v;
                    else rw = v;
                }
                if (!ok || !cur.match(TK_RPAREN)) {
                    err_code = -102;
                    skip_dead_expr(TK_RPAREN, TK_EOF);
                    cur.match(TK_RPAREN);
                } else {
                    unsigned hint = locality ? (3 - locality) * 2 : 1;
                    a.a64_system(0xf9800100u | (rw << 4) | hint); // prfm ..., [x8]
                }
                return {TID_VOID, false, 0, 0};
            }
#endif
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_EXTRACT_RET) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            return {tu_make_ptr(*env, TID_VOID), false, 0, 0};
        }
        if (k == TK_BUILTIN_FFS || k == TK_BUILTIN_FFSLL) {
            cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_FFS) a.test_rr32(RAX, RAX); else a.test_rr64(RAX, RAX);
            uint32_t jz = a.jcc_rel32(CC_E);
            if (k == TK_BUILTIN_FFS) a.bsf32(RAX, RAX); else a.bsf64(RAX, RAX);
            a.add_ri32(RAX, 1);
            uint32_t je = a.jmp_rel32();
            a.patch_branch(jz, a.pos);
            a.mov_ri32(RAX, 0);
            a.patch_branch(je, a.pos);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_OBJ_SIZE) {
#ifdef GPUCC_ARCH_D_ONLY
            bool dynamic = cur.tok_len() == sizeof("__builtin_dynamic_object_size")-1;
#endif
            cur.pos++; cur.match(TK_LPAREN);
#ifdef GPUCC_ARCH_D_ONLY
            uint32_t result;
            if ((env->compile_flags & CF_AARCH64) && dynamic && counted_member(false, result)) {
                cur.match(TK_COMMA);
                parse_const_expr(cur, *env, 0);
                cur.match(TK_RPAREN);
                return {result, false, 0, 0};
            }
#endif
            skip_dead_expr(TK_COMMA, TK_RPAREN);
            int64_t os_type = 0;
            if (cur.match(TK_COMMA)) os_type = parse_const_expr(cur, *env, 0);
            cur.match(TK_RPAREN);
            a.mov_ri64(RAX, (os_type & 2) ? 0ULL : ~0ULL);
            return {TID_U64, false, 0, 0};
        }
        if ((env->compile_flags & CF_AARCH64) &&
            (k == TK_BUILTIN_RET_ADDR || k == TK_BUILTIN_FRAME_ADDR)) {
            cur.pos++;
            uint32_t end = cur.kind()==TK_LPAREN ? cur.ts->d_match[cur.pos] : UINT32_MAX;
            int64_t level = 0;
            if (end>=cur.end || !is_range_pure_const(cur.pos+1,end,level) || level<0 || level>64) {
                err_code=-102;
                return {TID_VOIDPTR, false, 0, 0};
            }
            cur.pos=end+1;
            if (level) warnings |= env->warnings.enabled & AW_FRAME_ADDR;
            // Each AAPCS64 frame record holds the previous FP and saved LR.
            a.mov_rr64(RAX, RBP);
            for (int64_t i=0; i<level; ++i) a.mov_rm64(RAX, RAX, 0);
            if (k==TK_BUILTIN_RET_ADDR) {
                a.mov_rm64(RAX, RAX, 8);
#ifdef GPUCC_ARCH_D_ONLY
                if (env->compile_flags & CF_A64_PAC_RET) {
                    // XPACLRI strips the signature of LR without modifying SP.
                    a.a64_system(0xaa0803fe); // mov x30,x8
                    a.a64_system(0xd50320ff); // xpaclri
                    a.a64_system(0xaa1e03e8); // mov x8,x30
                }
#endif
            }
            return {TID_VOIDPTR, false, 0, 0};
        }
        if (k == TK_BUILTIN_RET_ADDR) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            a.mov_rm64(RAX, RBP, 8);
            return {TID_VOIDPTR, false, 0, 0};
        }
        if (k == TK_BUILTIN_FRAME_ADDR) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            a.mov_rr64(RAX, RBP);
            return {TID_VOIDPTR, false, 0, 0};
        }
        if (k == TK_BUILTIN_ALLOCA) {
            needs_guard = true;
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal szv = gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            emit_cast(ty_decay(*env, szv.type_id), TID_U64);
            a.add_ri64(RAX, 15);
            a.and_ri64(RAX, -16);
            a.sub_rr64(RSP, RAX);
            a.mov_rr64(RAX, RSP);
            return {TID_VOIDPTR, false, 0, 0};
        }
        // Keep ARM builtins self-contained even in the vDSO. The byte loop
        // supports arbitrary alignment, runtime sizes, and a zero byte count.
        bool memory_builtin = k == TK_BUILTIN_MEMSET || k == TK_BUILTIN_MEMCPY;
#ifdef GPUCC_ARCH_D_ONLY
        memory_builtin |= k == TK_BUILTIN_MEMMOVE;
#endif
        if (memory_builtin && (env->compile_flags & CF_AARCH64)) {
            cur.pos++;
            if (!cur.match(TK_LPAREN)) err_code = -102;
            gen_assign(depth + 1);
            a.push(RAX);
            if (!cur.match(TK_COMMA)) err_code = -102;
            ExprVal fill = gen_assign(depth + 1);
            if (k == TK_BUILTIN_MEMSET) emit_cast(ty_decay(*env, fill.type_id), TID_I32);
            a.push(RAX);
            if (!cur.match(TK_COMMA)) err_code = -102;
#ifdef GPUCC_ARCH_D_ONLY
            unsigned size_ir = a.pos;
#endif
            ExprVal size = gen_assign(depth + 1);
            emit_cast(ty_decay(*env, size.type_id), TID_U64);
            if (!cur.match(TK_RPAREN)) err_code = -102;
#ifdef GPUCC_ARCH_D_ONLY
            unsigned bytes = 0;
            bool fixed = (env->compile_flags & CF_A64_OPT) && a.take_a64_memory_size(size_ir,bytes);
            if (fixed || k == TK_BUILTIN_MEMMOVE) {
                a.pop(RSI);
                a.pop(RDI);
                a.a64_memory_op(k==TK_BUILTIN_MEMSET ? a64_memory::Fill :
                                k==TK_BUILTIN_MEMCPY ? a64_memory::Copy :
                                fixed ? a64_memory::Move : a64_memory::MoveRuntime,bytes);
                return {TID_VOIDPTR,false,0,0};
            }
#endif
            a.mov_rr64(RCX, RAX);
            a.pop(k == TK_BUILTIN_MEMSET ? RAX : RSI);
            a.pop(RDI);
            a.push(RDI);
            if (k == TK_BUILTIN_MEMSET) a.rep_stosb();
            else a.rep_movsb();
            a.pop(RAX);
            return {TID_VOIDPTR, false, 0, 0};
        }
        if (k == TK_BUILTIN_MEMCPY || k == TK_BUILTIN_MEMSET || k == TK_BUILTIN_MEMMOVE ||
            k == TK_BUILTIN_MEMCMP || k == TK_BUILTIN_STRLEN) {
            cur.pos++;
            const char* fn = (k == TK_BUILTIN_MEMCPY) ? "memcpy" :
                             (k == TK_BUILTIN_MEMSET) ? "memset" :
                             (k == TK_BUILTIN_MEMMOVE) ? "memmove" :
                             (k == TK_BUILTIN_MEMCMP) ? "memcmp" : "strlen";
            uint32_t flen = (k == TK_BUILTIN_MEMMOVE) ? 7u : 6u;
            uint32_t rt = (k == TK_BUILTIN_MEMCMP) ? TID_I32 :
                          (k == TK_BUILTIN_STRLEN) ? TID_U64 : TID_VOIDPTR;
            int32_t sid = find_or_add_extern_func(fn, flen, rt);
            if (sid >= 0) return gen_call(env->syms[sid].type_id, sid, depth + 1);
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            return {rt, false, 0, 0};
        }
        if (k == TK_BUILTIN_ADD_OVF || k == TK_BUILTIN_SUB_OVF || k == TK_BUILTIN_MUL_OVF) {
            // The lexer gives the pointer forms dedicated token kinds.
            // gen_primary maps the ARM64 predicate names at dispatch.
            bool overflow_predicate = cur.kind()==TK_IDENT;
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal va = gen_assign(depth + 1);
            a.push(RAX);
            cur.match(TK_COMMA);
            ExprVal vb = gen_assign(depth + 1);
            a.push(RAX);
            cur.match(TK_COMMA);
            ExprVal vp = gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            uint32_t dt = ty_decay(*env, vp.type_id);
            // GCC's _p forms evaluate the third expression for side
            // effects, then use its unpromoted type as the result range.
            uint32_t res_tid = overflow_predicate ? dt :
                (env->types[dt].kind == TY_PTR) ? env->types[dt].base : TID_U64;
            const TypeRec& rt = env->types[res_tid];
            if (!overflow_predicate) a.mov_rr64(R10, RAX); // res_ptr
            a.pop(R11);           // b
            a.pop(RAX);           // a
            bool is64 = (rt.size == 8);
            bool is_u = (rt.is_unsigned != 0);
#ifdef GPUCC_ARCH_D_ONLY
            if (env->compile_flags & CF_AARCH64) {
                // Each operand has its own signedness and width. The result
                // pointer defines the range, not the arithmetic conversions.
                const TypeRec& left = env->types[va.type_id];
                const TypeRec& right = env->types[vb.type_id];
                if (!ty_is_int(left) || !ty_is_int(right) || !ty_is_int(rt) ||
                    left.size>8 || right.size>8 || rt.size>8 ||
                    rt.kind == TY_BOOL || rt.kind == TY_ENUM ||
                    (!overflow_predicate && env->types[dt].kind != TY_PTR)) {
                    err_code = -103;
                } else {
                    auto format = [](const TypeRec& t) {
                        return (t.size * 8 - 1) | (t.is_unsigned ? 64u : 0u);
                    };
                    unsigned op = k == TK_BUILTIN_ADD_OVF ? 0 : k == TK_BUILTIN_SUB_OVF ? 1 : 2;
                    unsigned result=format(rt);
                    if (overflow_predicate && vp.bit_width)
                        result=(result & 64u) | (vp.bit_width-1u);
                    a.checked_arithmetic(format(left) | (format(right) << 8) |
                              (result << 16) | (op << 24));
                    if (!overflow_predicate) emit_store(res_tid, R10, 0);
                    a.mov_rr64(RAX, RCX);
                }
                return {TID_BOOL, false, 0, 0};
            }
#endif
            if (k == TK_BUILTIN_ADD_OVF) {
                if (is64) a.add_rr64(RAX, R11); else a.add_rr32(RAX, R11);
                a.setcc(is_u ? CC_B : CC_O, RCX);
            } else if (k == TK_BUILTIN_SUB_OVF) {
                if (is64) a.sub_rr64(RAX, R11); else a.sub_rr32(RAX, R11);
                a.setcc(is_u ? CC_B : CC_O, RCX);
            } else {
                // mul overflow: compute product (for 32/64-bit)
                if (is64) a.imul_rr64(RAX, R11); else a.imul_rr32(RAX, R11);
                a.setcc(CC_O, RCX);
            }
            emit_store(res_tid, R10, 0);
            a.mov_rr64(RAX, RCX);
            return {TID_BOOL, false, 0, 0};
        }
        if (k == TK_BUILTIN_BSWAP16 || k == TK_BUILTIN_BSWAP32 || k == TK_BUILTIN_BSWAP64) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_BSWAP16) {
                a.mov_rr32(RCX, RAX); a.shr_i64(RAX, 8); a.and_ri64(RAX, 0xFF);
                a.shl_i64(RCX, 8); a.and_ri64(RCX, 0xFF00); a.or_rr64(RAX, RCX);
                return {TID_U16, false, 0, 0};
            } else if (k == TK_BUILTIN_BSWAP32) {
                a.bswap32(RAX); return {TID_U32, false, 0, 0};
            } else {
                a.bswap64(RAX); return {TID_U64, false, 0, 0};
            }
        }
        if (k == TK_BUILTIN_CLZ || k == TK_BUILTIN_CLZLL) {
            cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_CLZ) { a.bsr32(RAX, RAX); a.xor_ri64(RAX, 31); }
            else { a.bsr64(RAX, RAX); a.xor_ri64(RAX, 63); }
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_CTZ || k == TK_BUILTIN_CTZLL) {
            cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_CTZ) a.bsf32(RAX, RAX); else a.bsf64(RAX, RAX);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_POPCOUNT || k == TK_BUILTIN_POPCOUNTLL) {
            cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_POPCOUNT) a.popcnt32(RAX, RAX); else a.popcnt64(RAX, RAX);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_INF) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            emit_float_imm(0x7FF0000000000000ULL, false);
            return {TID_F64, false, 0, 0};
        }
        if (k == TK_BUILTIN_NAN) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            emit_float_imm(0x7FF8000000000000ULL, false);
            return {TID_F64, false, 0, 0};
        }

        return {TID_I32, false, 0, 0};
    }

    __device__ __noinline__ ExprVal gen_postfix(int depth) {
        // Arch E Fast-Path: direct stack-local scalar `i++` / `i--` (ZERO IR_LEA, ZERO PUSH/POP -> unblocks RegAlloc!)
        if (cur.kind() == TK_IDENT && (cur.kind(1) == TK_INC || cur.kind(1) == TK_DEC)) {
            int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
            if (li >= 0 && sc->locals[li].kind == 0) {
                uint32_t ltid = sc->locals[li].type_id;
                const TypeRec& lt = env->types[ltid];
                if (!lt.is_atomic && !ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                    lt.kind != TY_FUNC && lt.kind != TY_VOID && !ty_is_float(lt)) {
                    if (sc->locals[li].known_kind == 1 || sc->locals[li].known_kind == 2) { sc->locals[li].known_kind = 0; const_memo_epoch++; }
                    bool is_inc = (cur.kind(1) == TK_INC);
                    int32_t slot = sc->locals[li].rbp_off;
                    cur.pos += 2;
                    emit_load(ltid, RBP, slot);
                    a.mov_rr64(R11, RAX); // preserve old value in R11 (no stack push/pop!)
                    int64_t step = (lt.kind == TY_PTR) ? (int64_t)arithmetic_size(lt.base) : 1;
                    if (!is_inc) step = -step;
                    a.add_ri64(RAX, (int32_t)step);
                    emit_cast(TID_I64, ltid);
                    emit_store(ltid, RBP, slot);
                    a.mov_rr64(RAX, R11); // return old value!
                    ExprVal v = {ltid, false, 0, 0};
                    // Continue postfix loop if followed by `[i]` or `->f` (e.g. `*p++` or `p++[0]`)!
                    uint8_t nk = cur.kind();
                    if (nk != TK_LBRACK && nk != TK_DOT && nk != TK_ARROW && nk != TK_LPAREN) return v;
                    // Fall into postfix loop with v!
                    uint32_t save_pos = cur.pos, save_code = a.pos, save_rel = a.num_relocs;
                    (void)save_pos; (void)save_code; (void)save_rel;
                    while (cur.pos < cur.end) {
                        uint8_t k2 = cur.kind();
                        if (k2 == TK_LBRACK) {
                            cur.pos++;
                            bool was_ptr = (env->types[v.type_id].kind == TY_PTR);
                            uint32_t ptid = ty_decay(*env, v.type_id);
                            uint32_t elem_tid = (env->types[ptid].kind == TY_PTR) ? env->types[ptid].base : TID_I8;
                            uint8_t new_as = was_ptr ? env->types[elem_tid].addr_space : (v.addr_space ? v.addr_space : env->types[elem_tid].addr_space);
                            a.push(RAX);
                            ExprVal iv = gen_expr(depth + 1);
                            cur.match(TK_RBRACK);
                            if (ty_is_float(env->types[iv.type_id])) emit_cast(iv.type_id, TID_I64);
                            uint32_t esz = arithmetic_size(elem_tid);
                            if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                            a.pop(RCX);
                            a.add_rr64(RAX, RCX);
                            if (env->types[elem_tid].kind != TY_ARRAY && !ty_is_agg(env->types[elem_tid])) emit_load(elem_tid, RAX, 0, new_as);
                            v = {elem_tid, true, 0, 0, new_as};
                        } else if (k2 == TK_ARROW) {
                            cur.pos++;
                            uint32_t dt = ty_decay(*env, v.type_id);
                            if (env->types[dt].kind == TY_PTR) v.type_id = env->types[dt].base;
                            uint8_t new_as = env->types[v.type_id].addr_space;
                            FieldRec f{}; uint32_t ex = 0;
                            if (cur.kind() == TK_IDENT) {
                                find_field_cached(v.type_id, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex);
                                cur.pos++;
                            }
                            uint32_t off = f.offset + ex;
                            if (off > 0) a.add_ri64(RAX, (int32_t)off);
                            if (!new_as) new_as = env->types[f.type_id].addr_space;
                            if (env->types[f.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[f.type_id])) {
                                emit_load(f.type_id, RAX, 0, new_as);
                                if (f.bit_width > 0) emit_bitfield_extract(f.type_id, f.bit_offset, f.bit_width);
                            }
                            v = {f.type_id, true, f.bit_offset, f.bit_width, new_as};
                        } else break;
                    }
                    return v;
                }
            }
        }

        uint32_t save_pos = cur.pos;
        uint32_t save_code = a.pos;
        uint32_t save_rel = a.num_relocs;

        ExprVal v = gen_primary(depth + 1);

        while (cur.pos < cur.end) {
            uint8_t k = cur.kind();
            if (k == TK_LBRACK) {
                cur.pos++;
                bool was_ptr = (env->types[v.type_id].kind == TY_PTR);
                uint32_t ptid = ty_decay(*env, v.type_id);
                uint32_t elem_tid = (env->types[ptid].kind == TY_PTR) ? env->types[ptid].base : TID_I8;
                uint8_t new_as = was_ptr ? env->types[elem_tid].addr_space : (v.addr_space ? v.addr_space : env->types[elem_tid].addr_space);
                a.push(RAX);
                ExprVal iv = gen_expr(depth + 1);
                cur.match(TK_RBRACK);
                if (ty_is_float(env->types[iv.type_id])) emit_cast(iv.type_id, TID_I64);
                // Handle reversed `idx[ptr]` too!
                if (env->types[v.type_id].kind != TY_PTR && env->types[v.type_id].kind != TY_ARRAY &&
                    (env->types[iv.type_id].kind == TY_PTR || env->types[iv.type_id].kind == TY_ARRAY)) {
                    uint32_t dt = ty_decay(*env, iv.type_id);
                    elem_tid = env->types[dt].base;
                    new_as = env->types[elem_tid].addr_space;
                    uint32_t esz = arithmetic_size(elem_tid);
                    a.pop(RCX);
                    if (esz > 1) a.imul_rri64(RCX, RCX, (int32_t)esz);
                    a.add_rr64(RAX, RCX);
                } else {
                    uint32_t esz = arithmetic_size(elem_tid);
                    if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                    a.pop(RCX);
                    a.add_rr64(RAX, RCX);
                }
                if (env->types[elem_tid].kind != TY_ARRAY && !ty_is_agg(env->types[elem_tid])) {
                    emit_load(elem_tid, RAX, 0, new_as);
                }
                v = {elem_tid, true, 0, 0, new_as};
            } else if (k == TK_DOT || k == TK_ARROW) {
                bool is_arrow = (k == TK_ARROW);
                cur.pos++;
                uint8_t new_as = v.addr_space;
                if (is_arrow) {
                    uint32_t dt = ty_decay(*env, v.type_id);
                    if (env->types[dt].kind == TY_PTR) v.type_id = env->types[dt].base;
                    new_as = env->types[v.type_id].addr_space;
                }
                FieldRec f{}; uint32_t ex = 0;
                if (cur.kind() == TK_IDENT) {
                    find_field_cached(v.type_id, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex);
                    cur.pos++;
                }
                uint32_t off = f.offset + ex;
                if (off > 0) a.add_ri64(RAX, (int32_t)off);
                if (!new_as) new_as = env->types[f.type_id].addr_space;
                if (env->types[f.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[f.type_id])) {
                    emit_load(f.type_id, RAX, 0, new_as);
                    if (f.bit_width > 0) emit_bitfield_extract(f.type_id, f.bit_offset, f.bit_width);
                }
                v = {f.type_id, true, f.bit_offset, f.bit_width, new_as};
            } else if (k == TK_LPAREN) {
                // Indirect call (function pointer or computed callee in RAX)
                uint32_t ftid = v.type_id;
                if (env->types[ftid].kind == TY_PTR) ftid = env->types[ftid].base;
                a.push(RAX);
                v = gen_call(ftid, -1, depth + 1);
            } else if (k == TK_INC || k == TK_DEC) {
                bool is_inc = (k == TK_INC);
                ExprVal lv = v;
                const TypeRec& vt_inc = env->types[v.type_id];
                bool popped_addr = (v.is_lval && v.bit_width == 0 &&
                                    !ty_is_agg(vt_inc) && vt_inc.kind != TY_ARRAY &&
                                    vt_inc.kind != TY_VA_LIST && vt_inc.kind != TY_FUNC &&
                                    a.try_pop_rax_load(save_code));
                if (!popped_addr) {
                    // Fallback: re-evaluate lvalue address cleanly by rewinding to save_pos!
                    cur.pos = save_pos;
                    a.pos = save_code;
                    a.num_relocs = save_rel;
                    lv = gen_addr(depth + 1);
                }
                cur.pos++; // consume ++/--
#ifdef GPUCC_ARCH_D_ONLY
                if (env->types[lv.type_id].is_atomic)
                    return emit_atomic_update(lv.type_id,k,true);
#endif
                if (a64_wide_int(*env,env->types[lv.type_id])) {
                    emit_wide_step(lv.type_id,is_inc,true);
                    v={lv.type_id,false,0,0};
                    break;
                }
                a.push(RAX); // save lvalue address
                if (ty_is_float(env->types[lv.type_id])) {
                    if (ty_is_half(env->types[lv.type_id])) err_code=-102;
                    emit_load(lv.type_id, RAX, 0);
                    a.movsd_rr(XMM2, XMM0); // old value
                    emit_float_imm(0x3FF0000000000000ULL, env->types[lv.type_id].kind == TY_F32); // 1.0 in XMM0
                    if (env->types[lv.type_id].kind == TY_F32) {
                        a.movss_rr(XMM1, XMM0); a.movss_rr(XMM0, XMM2);
                        if (is_inc) a.addss(XMM0, XMM1); else a.subss(XMM0, XMM1);
                    } else {
                        a.movsd_rr(XMM1, XMM0); a.movsd_rr(XMM0, XMM2);
                        if (is_inc) a.addsd(XMM0, XMM1); else a.subsd(XMM0, XMM1);
                    }
                    a.pop(RCX);
                    emit_store(lv.type_id, RCX, 0);
                    a.movsd_rr(XMM0, XMM2); // return OLD value!
                } else {
                    emit_load(lv.type_id, RAX, 0, lv.addr_space);
                    if (lv.bit_width > 0) emit_bitfield_extract(lv.type_id, lv.bit_off, lv.bit_width);
                    a.mov_rr64(R11, RAX); // save OLD value
                    int64_t step = (env->types[lv.type_id].kind == TY_PTR) ? (int64_t)arithmetic_size(env->types[lv.type_id].base) : 1;
                    if (!is_inc) step = -step;
                    a.add_ri64(RAX, (int32_t)step);
                    a.pop(RCX); // lvalue addr
                    a.push(R11);
                    if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
                    else emit_store(lv.type_id, RCX, 0, lv.addr_space);
                    a.pop(RAX); // return OLD value!
                }
                v = {lv.type_id, false, 0, 0};
                break;
            } else {
                break;
            }
        }
        return v;
    }

    __device__ void emit_wide_step(uint32_t tid, bool increment, bool postfix) {
        int32_t saved=0;
        if (postfix) {
            saved=alloc_stack(16,16);
            emit_store(tid,RBP,saved);
        }
        a.push(RAX);
        a.mov_rr64(RCX,RAX);
        a.mov_ri64(RAX,1);
        emit_binary_op(increment ? TK_PLUS : TK_MINUS,tid,TID_I64);
        a.pop(RCX);
        emit_store(tid,RCX,0);
        if (postfix) a.lea(RAX,RBP,saved,16);
    }

    __device__ __noinline__ ExprVal apply_prefix(uint8_t k, ExprVal v) {
        if (k == TK_PLUS) {
            uint32_t dt = ty_decay(*env, v.type_id);
            if (env->types[dt].kind==TY_FP16) { emit_cast(dt,TID_F32); dt=TID_F32; }
            if (ty_is_int(env->types[dt])) { uint32_t pt = ty_int_promote(*env, dt); emit_cast(dt, pt); dt = pt; }
            return {dt, false, 0, 0};
        }
        if (k == TK_MINUS) {
            uint32_t dt = ty_decay(*env, v.type_id);
            if (a64_wide_int(*env,env->types[dt])) {
                a.xor_rr32(RCX,RCX);
                emit_binary_op(TK_MINUS,TID_I64,dt);
                return {dt,false,0,0};
            }
            if (ty_is_float(env->types[dt])) {
#ifdef GPUCC_ARCH_D_ONLY
                // Subtraction from +0 loses the sign of -0 in copysign
                // arguments and can quiet a signaling NaN.
                if (env->compile_flags & CF_AARCH64) {
                    if (env->types[dt].kind==TY_FP16) { emit_cast(dt,TID_F32); dt=TID_F32; }
                    if (env->types[dt].kind==TY_F16) {
                        a.movd_rx(RAX,XMM0);
                        a.xor_ri64(RAX,0x8000);
                        a.movd_xr(XMM0,RAX);
                    } else a.a64_fp(A64Fp::Neg,env->types[dt].kind==TY_F32);
                    return {dt,false,0,0};
                }
#endif
                a.pxor_xx(XMM1, XMM1);
                if (env->types[dt].kind == TY_F32) { a.subss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); }
                else { a.subsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); }
            } else {
                uint32_t pt = ty_int_promote(*env, dt);
                emit_cast(dt, pt);
                dt = pt;
                if (env->types[dt].size <= 4) { a.neg32(RAX); if (!env->types[dt].is_unsigned) a.movsxd_rr(RAX, RAX); }
                else a.neg64(RAX);
            }
            return {dt, false, 0, 0};
        }
        if (k == TK_TILDE) {
            uint32_t dt = ty_int_promote(*env, ty_decay(*env, v.type_id));
            emit_cast(v.type_id, dt);
            if (a64_wide_int(*env,env->types[dt])) {
                a.mov_ri64(RCX,UINT64_MAX);
                emit_binary_op(TK_CARET,TID_I64,dt);
                return {dt,false,0,0};
            }
            if (env->types[dt].size <= 4) { a.not32(RAX); if (!env->types[dt].is_unsigned) a.movsxd_rr(RAX, RAX); }
            else a.not64(RAX);
            return {dt, false, 0, 0};
        }
        if (k == TK_BANG) {
            uint32_t dt = ty_decay(*env, v.type_id);
            if (ty_is_half(env->types[dt])) { emit_cast(dt,TID_F32); dt=TID_F32; }
            if (a64_wide_int(*env,env->types[dt])) emit_cast(dt,TID_BOOL);
            if (ty_is_float(env->types[dt])) {
                a.pxor_xx(XMM1, XMM1);
                if (env->types[dt].kind == TY_F32) a.ucomiss(XMM0, XMM1);
                else a.ucomisd(XMM0, XMM1);
                a.setcc(CC_E, RAX);
                a.setcc(CC_NP, RCX);
                a.and_rr64(RAX, RCX);
            } else {
                a.test_rr64(RAX, RAX);
                a.setcc(CC_E, RAX);
            }
            return {TID_I32, false, 0, 0};
        }
        return v; // __extension__ preserves the operand
    }

    __device__ __noinline__ ExprVal gen_unary(int depth) {
        if (expression_too_deep(depth)) return {TID_I32, false, 0, 0};
        uint8_t k = cur.kind();
        // Prefix chains consume a single recursive frame regardless of
        // length. Use the input tokens as the stack in right-to-left order.
        uint32_t first=cur.pos;
        while (k==TK_PLUS || k==TK_MINUS || k==TK_TILDE || k==TK_BANG || k==TK_EXTENSION) {
            ++cur.pos;
            k=cur.kind();
        }
        if (cur.pos!=first) {
            uint32_t top=cur.pos;
            if (expression_too_deep(depth+int(top-first))) return {TID_I32,false,0,0};
            ExprVal result=gen_unary(depth+1);
            while (top!=first && err_code!=-117) result=apply_prefix(__ldg(cur.kinds+--top),result);
            return result;
        }

        // Cast `(Type)unary` vs compound literal `(Type){...}` vs grouped expr `(expr)`
        if (k == TK_LPAREN) {
            uint8_t k1 = cur.kind(1);
            bool maybe_type = false;
            if (k1 == TK_IDENT) {
                // Fast local check: if `k1` is a local variable/enum (not typedef), it's NEVER a cast -> skip global tu_find_sym!
                int32_t li = find_local(cur.tok_val(1), cur.tok_str(1), cur.tok_len(1));
                maybe_type = (li < 0 || sc->locals[li].kind == 2);
            } else if (k1 != TK_LPAREN && k1 != TK_LBRACE && k1 != TK_INT && k1 != TK_CHAR && k1 != TK_FLOAT &&
                       k1 != TK_STR && k1 != TK_MINUS && k1 != TK_PLUS && k1 != TK_TILDE && k1 != TK_BANG &&
                       k1 != TK_STAR && k1 != TK_AMP && k1 != TK_INC && k1 != TK_DEC && k1 != TK_SIZEOF) {
                maybe_type = true;
            }
            if (maybe_type) {
                TokCursor probe{cur.ts, cur.pos + 1, cur.end};
                LocalTypedefTable lt_u = get_ltabs();
                if (is_type_start(probe, *env, &lt_u)) {
                    uint32_t save = cur.pos;
                    cur.pos++;
                    uint32_t tid = parse_type_name(cur, *env, 0, &lt_u);
                    if (cur.kind() == TK_RPAREN) {
                        cur.pos++;
                        if (cur.kind() == TK_LBRACE) {
                            // Compound literal -> handle in gen_postfix!
                            cur.pos = save;
                            return gen_postfix(depth + 1);
                        }
                        if ((env->compile_flags & CF_NO_SSE) && ty_is_int(env->types[tid])) {
                            uint32_t us = cur.pos, up = us, ue = us;
                            while (up < cur.end && (cur.kinds[up] == TK_PLUS || cur.kinds[up] == TK_MINUS)) up++;
                            if (up < cur.end && cur.kinds[up] == TK_LPAREN) {
                                uint32_t mr = cur.ts->d_match ? __ldg(cur.ts->d_match + up) : UINT32_MAX;
                                if (mr == UINT32_MAX || mr >= cur.end) {
                                    int pd = 1; uint32_t q = up + 1u;
                                    while (q < cur.end && pd > 0) {
                                        uint8_t qk = __ldg(cur.kinds + q);
                                        if (qk == TK_LPAREN) pd++;
                                        else if (qk == TK_RPAREN) { pd--; if (pd == 0) { mr = q; break; } }
                                        q++;
                                    }
                                }
                                if (mr != UINT32_MAX && mr < cur.end) ue = mr + 1u;
                            } else if (up < cur.end && cur.kinds[up] == TK_FLOAT) {
                                ue = up + 1u;
                            }
                            if (ue > us) {
                                uint8_t nk = (ue < cur.end) ? __ldg(cur.kinds + ue) : TK_EOF;
                                if (nk != TK_LBRACK && nk != TK_DOT && nk != TK_ARROW && nk != TK_LPAREN &&
                                    nk != TK_INC && nk != TK_DEC && try_emit_const_fp_as_int(us, ue, tid)) {
                                    cur.pos = ue;
                                    return {tid, false, 0, 0};
                                }
                            }
                        }
                        ExprVal v = gen_unary(depth + 1);
                        uint32_t from = ty_decay(*env, v.type_id);
                        if (env->types[from].kind == TY_PTR && env->types[tid].kind == TY_ENUM)
                            warnings |= env->warnings.enabled & AW_PTR_ENUM;
                        if ((env->warnings.enabled & AW_CAST_FUNCTION) && incompatible_callback(from,tid))
                            warnings |= AW_CAST_FUNCTION;
                        emit_cast(from, tid);
                        return {tid, false, 0, 0};
                    }
                    cur.pos = save;
                }
            }
        }

        if (k == TK_SIZEOF || k == TK_ALIGNOF) {
            bool is_al = (k == TK_ALIGNOF);
            unsigned start=cur.pos;
            auto size_value = [&](unsigned tid) {
                const TypeRec& t=env->types[tid];
                if (is_al) return (unsigned)t.align;
                unsigned bytes=arithmetic_size(tid,false);
                if (env->compile_flags & CF_ERR_ARRAY_DIV) {
                    // Match a direct sizeof(array) / sizeof(...) pair.
                    // Parenthesizing the divisor suppresses the diagnostic.
                    if (start==sizeof_divisor_pos && bytes!=sizeof_element_bytes) err_code=-114;
                    if (t.kind==TY_ARRAY && cur.kind()==TK_SLASH && cur.kind(1)==TK_SIZEOF) {
                        sizeof_divisor_pos=cur.pos+1;
                        sizeof_element_bytes=env->types[t.base].size;
                    }
                }
                return bytes;
            };
            cur.pos++;
            uint32_t tid = TID_I32;
            if (cur.kind() == TK_LPAREN) {
                // O(1) fast-path for Linux 7.x `BUILD_BUG_ON_ZERO(e)` (`sizeof(struct { _Static_assert(...); }) == 0`).
                if (cur.ts->d_match && cur.pos + 5u < cur.end &&
                    cur.kind(1) == TK_STRUCT && cur.kind(2) == TK_LBRACE && cur.kind(3) == TK_STATIC_ASSERT) {
                    uint32_t rp = __ldg(cur.ts->d_match + cur.pos);
                    uint32_t rb = __ldg(cur.ts->d_match + cur.pos + 2u);
                    if (rp != UINT32_MAX && rp < cur.end && rb == rp - 1u &&
                        is_static_assert_only_struct_dev(cur.kinds, cur.ts->d_match, cur.pos + 2u, rb)) {
                        cur.pos = rp + 1u;
                        a.mov_ri64(RAX, is_al ? 1u : 0u);
                        return {TID_U64, 0, 0, 0};
                    }
                }
                TokCursor probe{cur.ts, cur.pos + 1, cur.end};
                LocalTypedefTable lt_s = get_ltabs();
                if (is_type_start(probe, *env, &lt_s)) {
                    uint32_t save = cur.pos;
                    cur.pos++;
                    tid = parse_type_name(cur, *env, 0, &lt_s);
                    if (cur.kind() == TK_RPAREN) {
                        cur.pos++;
                        a.mov_ri64(RAX, size_value(tid));
                        return {TID_U64, false, 0, 0};
                    }
                    cur.pos = save;
                }
            }
            // sizeof(expr): parse expression for its type WITHOUT emitting code!
            uint32_t save_code = a.pos;
            uint32_t save_rel  = a.num_relocs;
            ExprVal v = gen_unary(depth + 1);
            a.pos = save_code;
            a.num_relocs = save_rel;
            tid = v.type_id;
            a.mov_ri64(RAX, size_value(tid));
            return {TID_U64, false, 0, 0};
        }

        if (k == TK_AMP) {
            needs_guard = true;
            cur.pos++;
            ExprVal lv = gen_addr(depth + 1, true);
            uint32_t ptid = lv.addr_space ? tu_make_ptr(*env, tu_make_addr_space(*env, lv.type_id, lv.addr_space))
                                          : tu_make_ptr(*env, lv.type_id);
            return {ptid, false, 0, 0};
        }
        if (k == TK_STAR) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            uint32_t pt = ty_decay(*env, v.type_id);
            uint32_t elem = (env->types[pt].kind == TY_PTR) ? env->types[pt].base : TID_I8;
            uint8_t as = env->types[elem].addr_space;
            if (env->types[elem].kind != TY_ARRAY && !ty_is_agg(env->types[elem]) && env->types[elem].kind != TY_FUNC) {
                emit_load(elem, RAX, 0, as);
            }
            return {elem, true, 0, 0, as};
        }
        if (k == TK_INC || k == TK_DEC) {
            bool is_inc = (k == TK_INC);
            // Arch E Fast-Path: direct stack-local scalar `++i` / `--i` (ZERO IR_LEA, ZERO PUSH/POP!)
            if (cur.kind(1) == TK_IDENT) {
                uint8_t nk = cur.kind(2);
                if (nk != TK_LBRACK && nk != TK_DOT && nk != TK_ARROW && nk != TK_LPAREN) {
                    uint32_t ip = cur.pos + 1;
                    int32_t li = find_local(cur.ts->d_val[ip], cur.ts->d_src + cur.ts->d_off[ip], cur.ts->d_len[ip]);
                    if (li >= 0 && sc->locals[li].kind == 0) {
                        uint32_t ltid = sc->locals[li].type_id;
                        const TypeRec& lt = env->types[ltid];
                        if (!lt.is_atomic && !ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                            lt.kind != TY_FUNC && lt.kind != TY_VOID && !ty_is_float(lt)) {
                            if (sc->locals[li].known_kind == 1 || sc->locals[li].known_kind == 2) { sc->locals[li].known_kind = 0; const_memo_epoch++; }
                            int32_t slot = sc->locals[li].rbp_off;
                            cur.pos += 2;
                            emit_load(ltid, RBP, slot);
                            int64_t step = (lt.kind == TY_PTR) ? (int64_t)arithmetic_size(lt.base) : 1;
                            if (!is_inc) step = -step;
                            a.add_ri64(RAX, (int32_t)step);
                            emit_cast(TID_I64, ltid);
                            emit_store(ltid, RBP, slot);
                            return {ltid, false, 0, 0};
                        }
                    }
                }
            }
            cur.pos++;
            ExprVal lv = gen_addr(depth + 1);
#ifdef GPUCC_ARCH_D_ONLY
            if (env->types[lv.type_id].is_atomic)
                return emit_atomic_update(lv.type_id,k);
#endif
            if (a64_wide_int(*env,env->types[lv.type_id])) {
                emit_wide_step(lv.type_id,is_inc,false);
                return {lv.type_id,false,0,0};
            }
            a.push(RAX);
            if (ty_is_float(env->types[lv.type_id])) {
                if (ty_is_half(env->types[lv.type_id])) err_code=-102;
                emit_load(lv.type_id, RAX, 0);
                a.movsd_rr(XMM2, XMM0);
                emit_float_imm(0x3FF0000000000000ULL, env->types[lv.type_id].kind == TY_F32);
                if (env->types[lv.type_id].kind == TY_F32) {
                    a.movss_rr(XMM1, XMM0); a.movss_rr(XMM0, XMM2);
                    if (is_inc) a.addss(XMM0, XMM1); else a.subss(XMM0, XMM1);
                } else {
                    a.movsd_rr(XMM1, XMM0); a.movsd_rr(XMM0, XMM2);
                    if (is_inc) a.addsd(XMM0, XMM1); else a.subsd(XMM0, XMM1);
                }
                a.pop(RCX);
                emit_store(lv.type_id, RCX, 0);
            } else {
                emit_load(lv.type_id, RAX, 0, lv.addr_space);
                if (lv.bit_width > 0) emit_bitfield_extract(lv.type_id, lv.bit_off, lv.bit_width);
                int64_t step = (env->types[lv.type_id].kind == TY_PTR) ? (int64_t)arithmetic_size(env->types[lv.type_id].base) : 1;
                if (!is_inc) step = -step;
                a.add_ri64(RAX, (int32_t)step);
                emit_cast(TID_I64, lv.type_id);
                a.pop(RCX);
                if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
                else emit_store(lv.type_id, RCX, 0, lv.addr_space);
            }
            return {lv.type_id, false, 0, 0};
        }
        return gen_postfix(depth + 1);
    }

    __device__ void check_sign_compare(uint8_t op, uint32_t left, uint32_t right, uint32_t common) {
        if (left!=right && env->types[left].kind==TY_ENUM && env->types[right].kind==TY_ENUM &&
            (op<TK_LT || op>TK_NE) && op!=TK_SHL && op!=TK_SHR)
            warnings |= env->warnings.enabled & AW_ENUM_BINARY;
        if (!(env->warnings.enabled & AW_SIGN_COMPARE) || op<TK_LT || op>TK_NE ||
            !env->types[common].is_unsigned || !ty_is_int(env->types[left]) ||
            !ty_is_int(env->types[right])) return;
        if (env->types[ty_int_promote(*env,left)].is_unsigned !=
            env->types[ty_int_promote(*env,right)].is_unsigned) warnings |= AW_SIGN_COMPARE;
    }

#ifdef GPUCC_ARCH_D_ONLY
#include "gpu_a64_wide.cuh"
#endif

    // Binary operator helper (LHS in RCX/XMM1, RHS in RAX/XMM0 -> result in RAX/XMM0)
    __device__ __noinline__ uint32_t emit_binary_op(uint8_t op, uint32_t ltid, uint32_t rtid) {
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];

#ifdef GPUCC_ARCH_D_ONLY
        if (a64_vector(*env, lt) || a64_vector(*env, rt)) {
            if (op != TK_CARET || !a64_vector(*env, lt) || !a64_vector(*env, rt)) err_code = -102;
            int32_t slot = alloc_stack(16, 16);
            a.lea(R10, RBP, slot, 16);
            a.a64_vector_op(VQ_EOR);
            a.mov_rr64(RAX, R10);
            return ltid;
        }
#endif
        // 128-bit integer binary operations (e.g. Linux lib/math/div64.c `(u128)a * b` & `prod >> 64`!)
        bool l128 = (lt.kind == TY_I128 || lt.kind == TY_U128);
        bool r128 = (rt.kind == TY_I128 || rt.kind == TY_U128);
        if (l128 || r128) {
#ifdef GPUCC_ARCH_D_ONLY
            if (env->compile_flags & CF_AARCH64) return emit_a64_wide(op, ltid, rtid);
#endif
            uint32_t res128 = (lt.kind == TY_U128 || rt.kind == TY_U128) ? TID_U128 : TID_I128;
            if (op == TK_STAR) {
                // Full 64x64 -> 128-bit multiply (RDX:RAX = lo(LHS) * lo(RHS))
                if (l128) a.mov_rm64(RCX, RCX, 0);
                if (r128) a.mov_rm64(RAX, RAX, 0);
                a.mul64(RCX);
                int32_t s = alloc_stack(16, 16);
                a.mov_mr64(RBP, s, RAX);
                a.mov_mr64(RBP, s + 8, RDX);
                a.lea(RAX, RBP, s, 16);
                return res128;
            }
            if (op == TK_SHR && l128) {
                // 128-bit right shift by RAX (handles both < 64 and >= 64 cleanly!)
                if (r128) a.mov_rm64(RAX, RAX, 0);
                a.mov_rr64(R10, RCX); // R10 = &lhs
                a.mov_rr64(RCX, RAX); // RCX = shift amount
                a.cmp_ri64(RCX, 64);
                uint32_t j_ge64 = a.jcc_rel32(CC_AE);
                // shift < 64: lo = (lo >> c) | (hi << (64-c)), hi = hi >> c
                a.mov_rm64(RAX, R10, 0);
                a.shr_cl64(RAX);
                a.mov_rm64(RDX, R10, 8);
                a.shr_cl64(RDX);
                a.test_rr64(RCX, RCX);
                uint32_t j_done1 = a.jcc_rel32(CC_E);
                a.mov_ri64(R11, 64);
                a.sub_rr64(R11, RCX);
                a.mov_rr64(RCX, R11);
                a.mov_rm64(R11, R10, 8);
                a.shl_cl64(R11);
                a.or_rr64(RAX, R11);
                uint32_t j_done2 = a.jmp_rel32();
                a.patch_branch(j_ge64, a.pos);
                a.sub_ri64(RCX, 64);
                a.mov_rm64(RAX, R10, 8);
                a.shr_cl64(RAX);
                a.xor_rr32(RDX, RDX);
                a.patch_branch(j_done1, a.pos);
                a.patch_branch(j_done2, a.pos);
                int32_t s = alloc_stack(16, 16);
                a.mov_mr64(RBP, s, RAX);
                a.mov_mr64(RBP, s + 8, RDX);
                a.lea(RAX, RBP, s, 16);
                return res128;
            }
            // Fallback for other 128-bit ops: load low 64 bits and run 64-bit op
            if (l128) { a.mov_rm64(RCX, RCX, 0); ltid = (lt.kind == TY_U128) ? TID_U64 : TID_I64; }
            if (r128) { a.mov_rm64(RAX, RAX, 0); rtid = (rt.kind == TY_U128) ? TID_U64 : TID_I64; }
            uint32_t r64 = emit_binary_op(op, ltid, rtid);
            if (op >= TK_LT && op <= TK_NE) return r64;
            emit_cast(r64, res128);
            return res128;
        }

        // Pointer arithmetic!
        if (op == TK_PLUS && (lt.kind == TY_PTR || rt.kind == TY_PTR)) {
            if (lt.kind == TY_PTR) {
                uint32_t esz = arithmetic_size(lt.base);
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.add_rr64(RAX, RCX);
                return ltid;
            } else {
                uint32_t esz = arithmetic_size(rt.base);
                if (esz > 1) a.imul_rri64(RCX, RCX, (int32_t)esz);
                a.add_rr64(RAX, RCX);
                return rtid;
            }
        }
        if (op == TK_MINUS && lt.kind == TY_PTR) {
            if (rt.kind == TY_PTR) {
                // ptr - ptr -> ptrdiff_t (signed 64-bit) divided by sizeof(*ptr)
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
                uint32_t esz = arithmetic_size(lt.base);
                if (esz > 1) {
                    a.mov_ri64(RCX, esz);
                    a.cqo();
                    a.idiv64(RCX);
                }
                return TID_I64;
            } else {
                uint32_t esz = arithmetic_size(lt.base);
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
                return ltid;
            }
        }

        // Floating-point arithmetic & comparisons
        if (ty_is_float(lt) || ty_is_float(rt)) {
            uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
            // Restrict _Float16 operations to conversions and comparisons
            // until there is a half-precision arithmetic implementation.
            if (ctid==TID_F16) {
                if (!ty_is_half(lt) || !ty_is_half(rt) || op<TK_LT || op>TK_NE) err_code=-102;
                ctid=TID_F32;
            }
            bool is_f32 = (env->types[ctid].kind == TY_F32);
            // Convert LHS (currently in RCX/XMM1) and RHS (RAX/XMM0) into XMM1 (LHS) and XMM0 (RHS)
            if (!ty_is_float(rt)) {
                a.movsd_rr(XMM2, XMM1); // preserve LHS
                emit_cast(rtid, ctid);  // RHS -> XMM0
                a.movsd_rr(XMM1, XMM2);
            } else if (rtid != ctid) {
                emit_cast(rtid, ctid);
            }
            if (!ty_is_float(lt)) {
                a.movsd_rr(XMM2, XMM0); // preserve RHS
                a.mov_rr64(RAX, RCX);
                emit_cast(ltid, ctid);  // LHS -> XMM0
                a.movsd_rr(XMM1, XMM0);
                a.movsd_rr(XMM0, XMM2);
            } else if (ltid != ctid) {
                a.movsd_rr(XMM2, XMM0);
                a.movsd_rr(XMM0, XMM1);
                emit_cast(ltid, ctid);
                a.movsd_rr(XMM1, XMM0);
                a.movsd_rr(XMM0, XMM2);
            }
            // Now XMM1 = LHS, XMM0 = RHS!
            switch (op) {
                case TK_PLUS:  if (is_f32) { a.addss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.addsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_MINUS: if (is_f32) { a.subss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.subsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_STAR:  if (is_f32) { a.mulss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.mulsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_SLASH: if (is_f32) { a.divss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.divsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_EQ:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_E, RAX); a.setcc(CC_NP, RCX); a.and_rr64(RAX, RCX); return TID_I32;
                case TK_NE:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_NE, RAX); a.setcc(CC_P, RCX); a.or_rr64(RAX, RCX); return TID_I32;
                case TK_LT:
                    if (is_f32) a.ucomiss(XMM0, XMM1); else a.ucomisd(XMM0, XMM1); // RHS > LHS (false on NaN!)
                    a.setcc(CC_A, RAX); return TID_I32;
                case TK_LE:
                    if (is_f32) a.ucomiss(XMM0, XMM1); else a.ucomisd(XMM0, XMM1);
                    a.setcc(CC_AE, RAX); return TID_I32;
                case TK_GT:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_A, RAX); return TID_I32;
                case TK_GE:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_AE, RAX); return TID_I32;
                default: return ctid;
            }
        }

        // Shifts: result type is promoted LHS type (C99 §6.5.7)!
        if (op == TK_SHL || op == TK_SHR) {
            uint32_t pt = ty_int_promote(*env, ltid);
            a.mov_rr64(RDX, RAX); // shift count -> RDX
            a.mov_rr64(RAX, RCX); // LHS -> RAX
            emit_cast(ltid, pt);
            a.mov_rr64(RCX, RDX); // shift count -> CL
            bool is64 = (env->types[pt].size == 8);
            bool is_u = env->types[pt].is_unsigned != 0;
            if (op == TK_SHL) { if (is64) a.shl_cl64(RAX); else a.shl_cl32(RAX); }
            else {
                if (is64) { if (is_u) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
                else { if (is_u) a.shr_cl32(RAX); else a.sar_cl32(RAX); }
            }
            if (!is64 && !is_u) a.movsxd_rr(RAX, RAX);
            return pt;
        }

        // Integer / Pointer binary ops: usual arithmetic conversions (or 64-bit unsigned if ptrs)
        uint32_t ctid = (lt.kind == TY_PTR || rt.kind == TY_PTR) ? TID_U64 : ty_usual_arith(*env, ltid, rtid);
        check_sign_compare(op,ltid,rtid,ctid);
        bool is64 = (env->types[ctid].size == 8);
        bool is_u = env->types[ctid].is_unsigned != 0;

        // Ensure both operands properly extended to ctid
        if (is64) {
            if (!lt.is_unsigned && lt.size < 8) a.movsxd_rr(RCX, RCX);
            if (!rt.is_unsigned && rt.size < 8) a.movsxd_rr(RAX, RAX);
        }

        // LHS = RCX, RHS = RAX!
        switch (op) {
            case TK_PLUS:
                if (is64) a.add_rr64(RAX, RCX);
                else { a.add_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_MINUS:
                if (is64) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                else { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_STAR:
                if (is64) a.imul_rr64(RAX, RCX);
                else { a.imul_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_SLASH:
            case TK_PERCENT:
                a.mov_rr64(R10, RAX); // divisor -> R10
                a.mov_rr64(RAX, RCX); // dividend -> RAX
                if (is64) {
                    if (is_u) { a.xor_rr32(RDX, RDX); a.div64(R10); }
                    else { a.cqo(); a.idiv64(R10); }
                    if (op == TK_PERCENT) a.mov_rr64(RAX, RDX);
                } else {
                    if (is_u) { a.xor_rr32(RDX, RDX); a.div32(R10); }
                    else { a.cdq(); a.idiv32(R10); }
                    if (op == TK_PERCENT) a.mov_rr32(RAX, RDX);
                    if (!is_u) a.movsxd_rr(RAX, RAX);
                }
                return ctid;
            case TK_AMP:
                if (is64) a.and_rr64(RAX, RCX); else { a.and_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_CARET:
                if (is64) a.xor_rr64(RAX, RCX); else { a.xor_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_PIPE:
                if (is64) a.or_rr64(RAX, RCX); else { a.or_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_EQ: case TK_NE: case TK_LT: case TK_LE: case TK_GT: case TK_GE: {
                if (is64) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
                uint8_t cc = CC_E;
                if (op == TK_EQ) cc = CC_E;
                else if (op == TK_NE) cc = CC_NE;
                else if (op == TK_LT) cc = is_u ? CC_B  : CC_L;
                else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
                else if (op == TK_GT) cc = is_u ? CC_A  : CC_G;
                else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
                a.setcc(cc, RAX);
                return TID_I32;
            }
            default: return ctid;
        }
    }

    __device__ __forceinline__ int binop_prec_of(uint8_t op) const {
        switch (op) {
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            case TK_PLUS: case TK_MINUS:                  return 9;
            case TK_SHL:  case TK_SHR:                    return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_EQ: case TK_NE:                       return 6;
            case TK_AMP:                                  return 5;
            case TK_CARET:                                return 4;
            case TK_PIPE:                                 return 3;
            case TK_LAND:                                 return 2;
            case TK_LOR:                                  return 1;
            default: return 0;
        }
    }

    __device__ __forceinline__ uint32_t int_lit_type(uint64_t val, uint16_t fl) const {
        bool is_u = (fl & TF_UNSIGNED) != 0;
        bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
        if (is_l) return is_u ? TID_U64 : TID_I64;
        if (is_u) return (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
        if (val > 0x7FFFFFFFULL) return (val > 0xFFFFFFFFULL || !(fl & TF_HEX)) ? ((val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64) : TID_U32;
        return TID_I32;
    }

    // Peek pure integer constant leaf (literal, char, local enum, or parenthesized `((14))`) WITHOUT emitting IR!
    __device__ __noinline__ bool try_peek_imm_leaf_slow(uint32_t& out_next, int64_t& out_val, uint32_t& out_tid) const {
        uint8_t k = cur.kind();
        if (k == TK_CHAR) {
            if (cur.kind(1) == TK_LBRACK) return false;
            out_val = (int64_t)cur.tok_val();
            out_tid = (cur.tok_flags() & TF_WIDE) ? wchar_tid(*env) : TID_I32;
            out_next = cur.pos + 1u;
            return true;
        }
        if (k == TK_LPAREN) {
            const uint32_t* dm = cur.ts->d_match;
            if (!dm) return false;
            uint32_t outer_rp = __ldg(dm + cur.pos);
            if (outer_rp == UINT32_MAX || outer_rp >= cur.end || outer_rp <= cur.pos + 1u) return false;
            uint8_t ka = (outer_rp + 1u < cur.end) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
            if (ka == TK_LBRACK || ka == TK_DOT || ka == TK_ARROW || ka == TK_LPAREN || ka == TK_INC || ka == TK_DEC || ka == TK_LBRACE) return false;
            uint32_t in_s = cur.pos + 1u, in_e = outer_rp;
            while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN && __ldg(dm + in_s) == in_e - 1u) {
                in_s++; in_e--;
            }
            if (in_e != in_s + 1u) return false;
            uint8_t ik = __ldg(cur.kinds + in_s);
            if (ik == TK_INT) {
                uint64_t val = __ldg(cur.vals + in_s);
                out_val = (int64_t)val;
                out_tid = int_lit_type(val, __ldg(cur.ts->d_flags + in_s));
                out_next = outer_rp + 1u;
                return true;
            }
            if (ik == TK_CHAR) {
                out_val = (int64_t)__ldg(cur.vals + in_s);
                out_tid = (__ldg(cur.ts->d_flags + in_s) & TF_WIDE) ? wchar_tid(*env) : TID_I32;
                out_next = outer_rp + 1u;
                return true;
            }
            if (ik == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + in_s), cur.src + __ldg(cur.offs + in_s), __ldg(cur.lens + in_s));
                if (li >= 0 && sc->locals[li].kind == 3) {
                    out_val = sc->locals[li].enum_val;
                    out_tid = sc->locals[li].type_id ? sc->locals[li].type_id : TID_I32;
                    out_next = outer_rp + 1u;
                    return true;
                }
            }
            return false;
        }
        if (k == TK_IDENT) {
            uint8_t k1 = cur.kind(1);
            if (k1 != TK_LBRACK && k1 != TK_DOT && k1 != TK_ARROW && k1 != TK_LPAREN && k1 != TK_INC && k1 != TK_DEC) {
                int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (li >= 0 && sc->locals[li].kind == 3) {
                    out_val = sc->locals[li].enum_val;
                    out_tid = sc->locals[li].type_id ? sc->locals[li].type_id : TID_I32;
                    out_next = cur.pos + 1u;
                    return true;
                }
            }
        }
        return false;
    }
    __device__ __forceinline__ bool try_peek_imm_leaf(uint32_t& out_next, int64_t& out_val, uint32_t& out_tid) const {
        uint8_t k = cur.kind();
        if (k == TK_INT) {
            if (cur.kind(1) == TK_LBRACK) return false;
            uint64_t val = cur.tok_val();
            out_val = (int64_t)val;
            out_tid = int_lit_type(val, cur.tok_flags());
            out_next = cur.pos + 1u;
            return true;
        }
        if (k == TK_LPAREN || k == TK_IDENT || k == TK_CHAR) return try_peek_imm_leaf_slow(out_next, out_val, out_tid);
        return false;
    }

    // Peek non-float local scalar variable leaf (`x` or `((x))`) WITHOUT emitting IR!
    __device__ __noinline__ bool try_peek_local_scalar_leaf_slow(uint32_t& out_next, int32_t& out_slot, uint32_t& out_tid) const {
        uint8_t k = cur.kind();
        uint32_t id_pos = UINT32_MAX, next_p = 0;
        if (k == TK_IDENT) {
            uint8_t k1 = cur.kind(1);
            if (k1 == TK_LBRACK || k1 == TK_DOT || k1 == TK_ARROW || k1 == TK_LPAREN || k1 == TK_INC || k1 == TK_DEC) return false;
            id_pos = cur.pos; next_p = cur.pos + 1u;
        } else if (k == TK_LPAREN) {
            const uint32_t* dm = cur.ts->d_match;
            if (!dm) return false;
            uint32_t outer_rp = __ldg(dm + cur.pos);
            if (outer_rp == UINT32_MAX || outer_rp >= cur.end || outer_rp <= cur.pos + 1u) return false;
            uint8_t ka = (outer_rp + 1u < cur.end) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
            if (ka == TK_LBRACK || ka == TK_DOT || ka == TK_ARROW || ka == TK_LPAREN || ka == TK_INC || ka == TK_DEC || ka == TK_LBRACE) return false;
            uint32_t in_s = cur.pos + 1u, in_e = outer_rp;
            while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN && __ldg(dm + in_s) == in_e - 1u) {
                in_s++; in_e--;
            }
            if (in_e != in_s + 1u || __ldg(cur.kinds + in_s) != TK_IDENT) return false;
            id_pos = in_s; next_p = outer_rp + 1u;
        } else {
            return false;
        }
        int32_t li = find_local(__ldg(cur.vals + id_pos), cur.src + __ldg(cur.offs + id_pos), __ldg(cur.lens + id_pos));
        if (li < 0 || sc->locals[li].kind != 0) return false;
        uint32_t tid = sc->locals[li].type_id;
        const TypeRec& lt = env->types[tid];
        if (lt.kind == TY_ARRAY || ty_is_agg(lt) || lt.kind == TY_VA_LIST || ty_is_float(lt) ||
            lt.kind == TY_I128 || lt.kind == TY_U128 || lt.kind == TY_VOID || lt.kind == TY_FUNC) return false;
        out_slot = sc->locals[li].rbp_off;
        out_tid  = tid;
        out_next = next_p;
        return true;
    }
    __device__ __forceinline__ bool try_peek_local_scalar_leaf(uint32_t& out_next, int32_t& out_slot, uint32_t& out_tid) const {
        uint8_t k = cur.kind();
        if (k != TK_IDENT && k != TK_LPAREN) return false;
        return try_peek_local_scalar_leaf_slow(out_next, out_slot, out_tid);
    }

    // Compile-time pure integer binary constant folder (e.g., `64 - (14)` -> `50`!)
    __device__ __noinline__ bool try_fold_int_const(uint8_t op, uint32_t ltid, int64_t lv, uint32_t rtid, int64_t rv,
                                                    int64_t& out_v, uint32_t& out_tid) const {
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];
        if (!ty_is_int(lt) || !ty_is_int(rt) || lt.size < 4 || rt.size < 4) return false;
        if (op == TK_SHL || op == TK_SHR) {
            uint32_t pt = ty_int_promote(*env, ltid);
            bool is64 = (env->types[pt].size == 8);
            bool is_u = (env->types[pt].is_unsigned != 0);
            if (rv < 0 || rv >= (is64 ? 64 : 32)) return false;
            if (is64) {
                out_v = (op == TK_SHL) ? (int64_t)((uint64_t)lv << rv)
                                       : (is_u ? (int64_t)((uint64_t)lv >> rv) : (lv >> rv));
            } else {
                uint32_t lu = (uint32_t)lv;
                if (op == TK_SHL) { uint32_t r = lu << rv; out_v = is_u ? (int64_t)r : (int64_t)(int32_t)r; }
                else out_v = is_u ? (int64_t)(lu >> rv) : (int64_t)((int32_t)lv >> rv);
            }
            out_tid = pt;
            return true;
        }
        if (op != TK_PLUS && op != TK_MINUS && op != TK_STAR && op != TK_AMP && op != TK_PIPE && op != TK_CARET &&
            (op < TK_LT || op > TK_NE)) return false;
        uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
        bool is64 = (env->types[ctid].size == 8);
        bool is_u = (env->types[ctid].is_unsigned != 0);
        uint64_t a64 = (lt.size < 8) ? (lt.is_unsigned ? (uint64_t)(uint32_t)lv : (uint64_t)(int64_t)(int32_t)lv) : (uint64_t)lv;
        uint64_t b64 = (rt.size < 8) ? (rt.is_unsigned ? (uint64_t)(uint32_t)rv : (uint64_t)(int64_t)(int32_t)rv) : (uint64_t)rv;
        if (op >= TK_LT && op <= TK_NE) {
            bool c = false;
            if (is64) {
                if (is_u) c = (op==TK_EQ)?(a64==b64):(op==TK_NE)?(a64!=b64):(op==TK_LT)?(a64<b64):(op==TK_LE)?(a64<=b64):(op==TK_GT)?(a64>b64):(a64>=b64);
                else { int64_t sa=(int64_t)a64, sb=(int64_t)b64; c = (op==TK_EQ)?(sa==sb):(op==TK_NE)?(sa!=sb):(op==TK_LT)?(sa<sb):(op==TK_LE)?(sa<=sb):(op==TK_GT)?(sa>sb):(sa>=sb); }
            } else {
                if (is_u) { uint32_t ua=(uint32_t)a64, ub=(uint32_t)b64; c = (op==TK_EQ)?(ua==ub):(op==TK_NE)?(ua!=ub):(op==TK_LT)?(ua<ub):(op==TK_LE)?(ua<=ub):(op==TK_GT)?(ua>ub):(ua>=ub); }
                else { int32_t sa=(int32_t)a64, sb=(int32_t)b64; c = (op==TK_EQ)?(sa==sb):(op==TK_NE)?(sa!=sb):(op==TK_LT)?(sa<sb):(op==TK_LE)?(sa<=sb):(op==TK_GT)?(sa>sb):(sa>=sb); }
            }
            out_v = c ? 1 : 0; out_tid = TID_I32; return true;
        }
        uint64_t res = 0;
        if (op == TK_PLUS) res = a64 + b64;
        else if (op == TK_MINUS) res = a64 - b64;
        else if (op == TK_STAR) res = a64 * b64;
        else if (op == TK_AMP) res = a64 & b64;
        else if (op == TK_PIPE) res = a64 | b64;
        else res = a64 ^ b64;
        if (!is64) res = is_u ? (uint64_t)(uint32_t)res : (uint64_t)(int64_t)(int32_t)res;
        out_v = (int64_t)res;
        out_tid = ctid;
        return true;
    }

    // Direct immediate-RHS binary op emission (RAX = LHS, rval = imm RHS -> RAX; ZERO PUSH/POP/MOV!)
    __device__ __forceinline__ bool try_emit_binary_op_imm(uint8_t op, uint32_t ltid, int64_t rval, uint32_t rtid, uint32_t& out_tid) {
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];
        if (!ty_is_int(rt)) return false;
        // Pointer +/- imm or ptr ==/!= 0
        if (lt.kind == TY_PTR) {
            if ((op == TK_PLUS || op == TK_MINUS) && rval >= -100000000LL && rval <= 100000000LL) {
                uint32_t esz = arithmetic_size(lt.base);
                int64_t scale = (esz > 1) ? (int64_t)esz : 1LL;
                if (scale <= 1048576LL) {
                    int64_t delta = rval * scale;
                    if (delta >= -2147483648LL && delta <= 2147483647LL) {
                        if (delta != 0) {
                            if (op == TK_PLUS) a.add_ri64(RAX, (int32_t)delta);
                            else a.sub_ri64(RAX, (int32_t)delta);
                        }
                        out_tid = ltid;
                        return true;
                    }
                }
            } else if ((op == TK_EQ || op == TK_NE) && rval == 0) {
                a.cmp_ri64(RAX, 0);
                a.setcc(op == TK_EQ ? CC_E : CC_NE, RAX);
                out_tid = TID_I32;
                return true;
            }
            return false;
        }
        if (!ty_is_int(lt)) return false;
        if (op == TK_SHL || op == TK_SHR) {
            uint32_t pt = ty_int_promote(*env, ltid);
            bool is64 = (env->types[pt].size == 8);
            bool is_u = (env->types[pt].is_unsigned != 0);
            if (rval < 0 || rval >= (is64 ? 64 : 32)) return false;
            emit_cast(ltid, pt);
            if (rval != 0) {
                if (is64) {
                    if (op == TK_SHL) a.shl_i64(RAX, (uint8_t)rval);
                    else if (is_u) a.shr_i64(RAX, (uint8_t)rval);
                    else a.sar_i64(RAX, (uint8_t)rval);
                } else {
                    if (op == TK_SHL) {
                        a.shl_i64(RAX, (uint8_t)rval);
                        if (is_u) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX);
                    } else if (is_u) {
                        a.mov_rr32(RAX, RAX);
                        a.shr_i64(RAX, (uint8_t)rval);
                    } else {
                        a.movsxd_rr(RAX, RAX);
                        a.sar_i64(RAX, (uint8_t)rval);
                    }
                }
            }
            out_tid = pt;
            return true;
        }
        if (op != TK_PLUS && op != TK_MINUS && op != TK_STAR && op != TK_AMP && op != TK_PIPE && op != TK_CARET &&
            (op < TK_LT || op > TK_NE)) return false;
        uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
        bool is64 = (env->types[ctid].size == 8);
        bool is_u = (env->types[ctid].is_unsigned != 0);
        if (rt.is_unsigned || rval < 0) check_sign_compare(op,ltid,rtid,ctid);
        if ((env->warnings.enabled & (AW_LIMITS | AW_RANGE)) && op>=TK_LT && op<=TK_NE) {
            // Restrict range checks to comparisons preserving the input
            // value. Unsigned conversions can otherwise wrap either side.
            bool outside=false, boundary=false;
            if (lt.is_unsigned && rval==0 && (op==TK_LT || op==TK_GE)) boundary=true;
            if (lt.size && lt.size<8 && !rt.is_unsigned && !is_u) {
                int64_t top = 1ll << (lt.size*8 - !lt.is_unsigned);
                int64_t low = lt.is_unsigned ? 0 : -top;
                if (lt.kind==TY_BOOL) top=2;
                outside = rval<low || rval>=top;
                boundary |= (rval==low && (op==TK_LT || op==TK_GE)) ||
                            (rval==top-1 && (op==TK_GT || op==TK_LE));
            }
            if (outside) warnings |= env->warnings.enabled & AW_RANGE;
            if (outside || boundary) warnings |= env->warnings.enabled & AW_LIMITS;
        }
        int64_t imm64 = (rt.size < 8) ? (rt.is_unsigned ? (int64_t)(uint64_t)(uint32_t)rval : (int64_t)(int32_t)rval) : rval;
        if (is64 && (imm64 < -2147483648LL || imm64 > 2147483647LL)) return false;
        if (is64 && !lt.is_unsigned && lt.size < 8) a.movsxd_rr(RAX, RAX);
        int32_t imm32 = (int32_t)imm64;
        if (op == TK_PLUS) {
            if (is64) a.add_ri64(RAX, imm32); else { a.add_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_MINUS) {
            if (is64) a.sub_ri64(RAX, imm32); else { a.sub_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_STAR) {
            a.imul_rri64(RAX, RAX, imm32);
            if (!is64) { if (is_u) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_AMP) {
            if (is64) a.and_ri64(RAX, imm32); else { a.and_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_PIPE) {
            if (is64) a.or_ri64(RAX, imm32); else { a.or_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_CARET) {
            if (is64) a.xor_ri64(RAX, imm32); else { a.xor_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (is64) a.cmp_ri64(RAX, imm32); else a.cmp_ri32(RAX, imm32);
        uint8_t cc = CC_E;
        if (op == TK_EQ) cc = CC_E;
        else if (op == TK_NE) cc = CC_NE;
        else if (op == TK_LT) cc = is_u ? CC_B  : CC_L;
        else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
        else if (op == TK_GT) cc = is_u ? CC_A  : CC_G;
        else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
        a.setcc(cc, RAX);
        out_tid = TID_I32;
        return true;
    }

    // Shared compact integer binary op emitter (+, -, *, <<, >>, &, |, ^, ==, !=, <, <=, >, >=)
    __device__ __forceinline__ uint32_t emit_binary_op_fast(uint8_t op, uint32_t ltid, uint32_t rtid) {
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];
        if (ty_is_int(lt) && ty_is_int(rt)) {
            if (op == TK_SHL || op == TK_SHR) {
                uint32_t pt = ty_int_promote(*env, ltid);
                a.mov_rr64(RDX, RAX);
                a.mov_rr64(RAX, RCX);
                emit_cast(ltid, pt);
                a.mov_rr64(RCX, RDX);
                bool is64 = (env->types[pt].size == 8);
                bool is_u = env->types[pt].is_unsigned != 0;
                if (op == TK_SHL) { if (is64) a.shl_cl64(RAX); else a.shl_cl32(RAX); }
                else {
                    if (is64) { if (is_u) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
                    else { if (is_u) a.shr_cl32(RAX); else a.sar_cl32(RAX); }
                }
                if (!is64 && !is_u) a.movsxd_rr(RAX, RAX);
                return pt;
            }
            if (op == TK_PLUS || op == TK_MINUS || op == TK_STAR || op == TK_AMP || op == TK_CARET || op == TK_PIPE ||
                (op >= TK_LT && op <= TK_NE)) {
                uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
                check_sign_compare(op,ltid,rtid,ctid);
                bool is64 = (env->types[ctid].size == 8);
                bool is_u = env->types[ctid].is_unsigned != 0;
                if (is64) {
                    if (!lt.is_unsigned && lt.size < 8) a.movsxd_rr(RCX, RCX);
                    if (!rt.is_unsigned && rt.size < 8) a.movsxd_rr(RAX, RAX);
                }
                if (op == TK_PLUS) {
                    if (is64) a.add_rr64(RAX, RCX); else { a.add_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_MINUS) {
                    if (is64) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                    else { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_STAR) {
                    if (is64) a.imul_rr64(RAX, RCX); else { a.imul_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_AMP) {
                    if (is64) a.and_rr64(RAX, RCX); else { a.and_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_CARET) {
                    if (is64) a.xor_rr64(RAX, RCX); else { a.xor_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_PIPE) {
                    if (is64) a.or_rr64(RAX, RCX); else { a.or_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (is64) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
                uint8_t cc = CC_E;
                if (op == TK_EQ) cc = CC_E;
                else if (op == TK_NE) cc = CC_NE;
                else if (op == TK_LT) cc = is_u ? CC_B  : CC_L;
                else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
                else if (op == TK_GT) cc = is_u ? CC_A  : CC_G;
                else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
                a.setcc(cc, RAX);
                return TID_I32;
            }
        }
        return emit_binary_op(op, ltid, rtid);
    }

    __device__ __noinline__ bool try_emit_binary_op_imm_ni(uint8_t op, uint32_t ltid, int64_t rval, uint32_t rtid, uint32_t& out_tid) {
        return try_emit_binary_op_imm(op, ltid, rval, rtid, out_tid);
    }
    __device__ __noinline__ uint32_t emit_binary_op_fast_ni(uint8_t op, uint32_t ltid, uint32_t rtid) {
        return emit_binary_op_fast(op, ltid, rtid);
    }

    // Outlined Fast-Path C helper for `arr_or_ptr[imm | local | local +/- imm]` (keeps gen_binop compact in L1I!)
    __device__ __noinline__ bool try_gen_binop_arr_leaf(ExprVal& out_lhs) {
        uint32_t rb = __ldg(cur.ts->d_match + cur.pos + 1u);
        if (rb == UINT32_MAX || rb >= cur.end || (rb != cur.pos + 3u && rb != cur.pos + 5u)) return false;
        uint8_t ka = (rb + 1u < cur.end) ? __ldg(cur.kinds + rb + 1u) : TK_EOF;
        if (ka == TK_LBRACK || ka == TK_DOT || ka == TK_ARROW || ka == TK_LPAREN || ka == TK_INC || ka == TK_DEC) return false;
        uint8_t base_kind = 0; // 1=local_arr, 2=local_ptr, 3=global_arr
        int32_t base_slot = 0;
        uint32_t base_sid = 0, base_tid = 0;
        int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
        if (li >= 0) {
            if (sc->locals[li].kind == 0) {
                base_tid = sc->locals[li].type_id;
                uint8_t bk = env->types[base_tid].kind;
                if (bk == TY_ARRAY) { base_kind = 1; base_slot = sc->locals[li].rbp_off; }
                else if (bk == TY_PTR) { base_kind = 2; base_slot = sc->locals[li].rbp_off; }
            }
        } else {
            int32_t sid = find_global_sym_cached(cur.tok_val(), cur.tok_str(), cur.tok_len());
            if (sid >= 0 && env->syms[sid].kind == SYM_VAR && env->types[env->syms[sid].type_id].kind == TY_ARRAY) {
                base_kind = 3; base_sid = (uint32_t)sid; base_tid = env->syms[sid].type_id;
            }
        }
        if (base_kind == 0) return false;
        uint32_t elem_tid = env->types[base_tid].base;
        const TypeRec& et = env->types[elem_tid];
        if (ty_is_agg(et) || et.kind == TY_ARRAY || et.kind == TY_VA_LIST ||
            et.kind == TY_FUNC || et.kind == TY_VOID || et.size == 0) return false;
        uint32_t esz = et.size;
        uint8_t new_as = (base_kind == 2) ? et.addr_space : (env->types[base_tid].addr_space ? env->types[base_tid].addr_space : et.addr_space);
        uint32_t p_i = cur.pos + 2u;
        uint8_t k_i = __ldg(cur.kinds + p_i);
        bool handled_arr = false;
        if (rb == cur.pos + 3u && k_i == TK_INT) {
            uint64_t ic = __ldg(cur.vals + p_i);
            if (ic <= 0x100000ULL) {
                int64_t boff = (int64_t)ic * (int64_t)esz;
                if (boff <= 0x7FFFFFFFLL) {
                    if (base_kind == 1 && !new_as && (ka < TK_ASSIGN || ka > TK_OR_ASSIGN)) {
                        emit_load(elem_tid, RBP, base_slot + (int32_t)boff);
                    } else {
                        if (base_kind == 1) a.lea(RAX, RBP, base_slot, env->types[base_tid].size ? env->types[base_tid].size : 8u);
                        else if (base_kind == 2) a.mov_rm64(RAX, RBP, base_slot);
                        else emit_sym_addr(RAX, base_sid);
                        if (boff != 0) a.add_ri64(RAX, (int32_t)boff);
                        emit_load(elem_tid, RAX, 0, new_as);
                    }
                    handled_arr = true;
                }
            }
        } else if (k_i == TK_IDENT) {
            bool ok_idx = (rb == cur.pos + 3u);
            uint8_t op_i = 0; uint64_t dval = 0;
            if (!ok_idx && rb == cur.pos + 5u) {
                op_i = __ldg(cur.kinds + p_i + 1u);
                if ((op_i == TK_PLUS || op_i == TK_MINUS) && __ldg(cur.kinds + p_i + 2u) == TK_INT) {
                    dval = __ldg(cur.vals + p_i + 2u);
                    if (dval <= 0x7FFFFFFFULL) ok_idx = true;
                }
            }
            if (ok_idx) {
                int32_t ili = find_local(__ldg(cur.vals + p_i), cur.src + __ldg(cur.offs + p_i), __ldg(cur.lens + p_i));
                if (ili >= 0 && sc->locals[ili].kind == 0) {
                    uint32_t itid = sc->locals[ili].type_id;
                    const TypeRec& it = env->types[itid];
                    if (ty_is_int(it) && (op_i == 0 || !it.is_unsigned || it.size == 8)) {
                        emit_load(itid, RBP, sc->locals[ili].rbp_off);
                        if (op_i != 0 && dval != 0) {
                            if (op_i == TK_PLUS) a.add_ri64(RAX, (int32_t)dval);
                            else a.sub_ri64(RAX, (int32_t)dval);
                        }
                        if (esz == 8u) a.shl_i64(RAX, 3);
                        else if (esz == 4u) a.shl_i64(RAX, 2);
                        else if (esz == 2u) a.shl_i64(RAX, 1);
                        else if (esz > 1u) a.imul_rri64(RAX, RAX, (int32_t)esz);
                        if (base_kind == 1) a.lea(RCX, RBP, base_slot, env->types[base_tid].size ? env->types[base_tid].size : 8u);
                        else if (base_kind == 2) a.mov_rm64(RCX, RBP, base_slot);
                        else emit_sym_addr(RCX, base_sid);
                        a.add_rr64(RAX, RCX);
                        emit_load(elem_tid, RAX, 0, new_as);
                        handled_arr = true;
                    }
                }
            }
        }
        if (handled_arr) {
            cur.pos = rb + 1u;
            out_lhs = {elem_tid, true, 0, 0, new_as};
            return true;
        }
        return false;
    }

    __device__ __noinline__ void skip_logical_rhs(uint8_t stop_op) {
        // Skip tokens of an unevaluated `0 && rhs` or `1 || rhs` operand using O(1) d_match jumps!
        const uint32_t* dm = cur.ts->d_match;
        int pd = 0, bd = 0, sd = 0;
        while (cur.pos < cur.end) {
            uint8_t k = cur.kind();
            if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                if (dm) { uint32_t m = __ldg(dm + cur.pos); if (m != UINT32_MAX && m < cur.end) { cur.pos = m + 1; continue; } }
                if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                cur.pos++; continue;
            }
            if (k == TK_RPAREN) { if (pd == 0) break; pd--; cur.pos++; continue; }
            if (k == TK_RBRACE) { if (bd == 0) break; bd--; cur.pos++; continue; }
            if (k == TK_RBRACK) { if (sd == 0) break; sd--; cur.pos++; continue; }
            if (pd == 0 && bd == 0 && sd == 0) {
                if (k == TK_COMMA || k == TK_SEMI || k == TK_COLON || k == TK_QUEST ||
                    (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_LOR ||
                    (stop_op == TK_LAND && k == TK_LAND)) {
                    break;
                }
            }
            cur.pos++;
        }
    }

    struct BinFrame {
        uint8_t  kind;   // 0 = pending binary op (prec >= 3), 1 = opened non-cast '('
        uint8_t  op;     // kind==0: binary op
        uint8_t  prec;   // kind==0: operator precedence
        uint8_t  flags;  // kind==0: bit0=lfloat, bit1=lhs_in_imm; kind==1: saved a.overflow
        uint32_t u0;     // kind==0: decayed ltid;     kind==1: saved cur.end
        uint32_t u1;     // kind==0: push_ir_pos;      kind==1: outer_rp
        uint32_t u2;     // kind==0: after_push_pos;   kind==1: in_s
        uint32_t u3;     // kind==0: push_rel_s;       kind==1: ir_s
        int64_t  imm;    // kind==0: constant LHS val; kind==1: (save_la << 32) | rel_s
    };

    // Iterative non-recursive binary + parenthesized expression parser with direct imm/leaf emission & const folding!
    __device__ __noinline__ ExprVal gen_binop(int min_prec, int depth) {
        if (expression_too_deep(depth)) return {TID_I32, false, 0, 0};
        BinFrame stk[16];
        int sp = 0;
        uint32_t lhs_tok_s = cur.pos;
        uint32_t clause_tok_s = cur.pos;
        uint32_t lhs_ir_s  = a.pos;
        uint32_t lhs_rel_s = a.num_relocs;
        bool     lhs_ovf_s = a.overflow;
        int8_t   lhs_known_bool = -1;
        bool     has_runtime_lhs = false;
        bool     need_bool_norm  = false;

        ExprVal  lhs{TID_I32, false, 0, 0};
        bool     cur_is_imm = false;
        int64_t  cur_imm    = 0;
        uint32_t cur_imm_ir = 0;

    fetch_operand:
        while (true) {
            uint32_t next_p = 0, tid_f = 0;
            int64_t  iv_f = 0;
            int32_t  slot_f = 0;
            if (try_peek_imm_leaf(next_p, iv_f, tid_f)) {
                cur_imm_ir = a.pos;
                a.mov_ri64(RAX, (uint64_t)iv_f);
                cur.pos = next_p;
                lhs = {tid_f, false, 0, 0};
                cur_is_imm = true;
                cur_imm = iv_f;
                break;
            }
            if (try_peek_local_scalar_leaf(next_p, slot_f, tid_f)) {
                emit_load(tid_f, RBP, slot_f);
                cur.pos = next_p;
                lhs = {tid_f, true, 0, 0};
                cur_is_imm = false;
                has_runtime_lhs = true;
                break;
            }
            // Fast-Path A: Unary `~`, `!`, `-`, `+` on immediate or local scalar leaf (e.g. `~(e)`, `-1`, `!x`!)
            {
                uint8_t uk = cur.kind();
                if (uk == TK_TILDE || uk == TK_BANG || uk == TK_MINUS || uk == TK_PLUS) {
                    uint32_t save_up = cur.pos;
                    cur.pos++;
                    if (try_peek_imm_leaf(next_p, iv_f, tid_f) && ty_is_int(env->types[tid_f])) {
                        uint32_t pt = ty_int_promote(*env, tid_f);
                        bool is64 = (env->types[pt].size == 8);
                        bool is_u = (env->types[pt].is_unsigned != 0);
                        int64_t rv = iv_f;
                        uint32_t rt_u = pt;
                        if (uk == TK_MINUS) {
                            rv = is64 ? (int64_t)(0ULL - (uint64_t)iv_f)
                                      : (is_u ? (int64_t)(uint32_t)(0u - (uint32_t)iv_f) : (int64_t)(int32_t)(0u - (uint32_t)iv_f));
                        } else if (uk == TK_TILDE) {
                            rv = is64 ? ~iv_f
                                      : (is_u ? (int64_t)(uint32_t)(~(uint32_t)iv_f) : (int64_t)(int32_t)(~(uint32_t)iv_f));
                        } else if (uk == TK_BANG) {
                            rv = (iv_f == 0) ? 1 : 0; rt_u = TID_I32;
                        }
                        cur_imm_ir = a.pos;
                        a.mov_ri64(RAX, (uint64_t)rv);
                        cur.pos = next_p;
                        lhs = {rt_u, false, 0, 0};
                        cur_is_imm = true;
                        cur_imm = rv;
                        break;
                    }
                    if (try_peek_local_scalar_leaf(next_p, slot_f, tid_f) &&
                        (ty_is_int(env->types[tid_f]) || (uk == TK_BANG && env->types[tid_f].kind == TY_PTR))) {
                        emit_load(tid_f, RBP, slot_f);
                        cur.pos = next_p;
                        if (uk == TK_BANG) {
                            a.test_rr64(RAX, RAX); a.setcc(CC_E, RAX);
                            lhs = {TID_I32, false, 0, 0};
                        } else {
                            uint32_t pt = ty_int_promote(*env, tid_f);
                            emit_cast(tid_f, pt);
                            bool is64 = (env->types[pt].size == 8);
                            bool is_u = (env->types[pt].is_unsigned != 0);
                            if (uk == TK_MINUS) { if (is64) a.neg64(RAX); else { a.neg32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); } }
                            else if (uk == TK_TILDE) { if (is64) a.not64(RAX); else { a.not32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); } }
                            lhs = {pt, false, 0, 0};
                        }
                        cur_is_imm = false;
                        has_runtime_lhs = true;
                        break;
                    }
                    cur.pos = save_up;
                }
            }
            // Fast-Path B: `local_ptr->field` & `local_struct.field` (0 ABI calls, zero-rewind compatible on `->`!)
            if (cur.kind() == TK_IDENT && (cur.kind(1) == TK_ARROW || cur.kind(1) == TK_DOT) && cur.kind(2) == TK_IDENT) {
                bool is_arr = (cur.kind(1) == TK_ARROW);
                uint8_t k3 = cur.kind(3);
                if (k3 != TK_LBRACK && k3 != TK_DOT && k3 != TK_ARROW && k3 != TK_LPAREN && k3 != TK_INC && k3 != TK_DEC &&
                    (is_arr || k3 < TK_ASSIGN || k3 > TK_OR_ASSIGN)) {
                    int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                    if (li >= 0 && sc->locals[li].kind == 0) {
                        uint32_t btid = sc->locals[li].type_id;
                        uint32_t stid = UINT32_MAX;
                        if (is_arr && env->types[btid].kind == TY_PTR) stid = env->types[btid].base;
                        else if (!is_arr && ty_is_agg(env->types[btid])) stid = btid;
                        if (stid != UINT32_MAX) {
                            FieldRec f{}; uint32_t ex = 0;
                            if (find_field_cached(stid, cur.tok_val(2), cur.tok_str(2), cur.tok_len(2), f, ex) &&
                                f.bit_width == 0 && f.type_id < env->max_types) {
                                const TypeRec& ft = env->types[f.type_id];
                                if (!ty_is_agg(ft) && ft.kind != TY_ARRAY && ft.kind != TY_VA_LIST &&
                                    ft.kind != TY_FUNC && ft.kind != TY_VOID) {
                                    uint32_t off = f.offset + ex;
                                    uint8_t new_as = is_arr ? env->types[stid].addr_space : 0;
                                    if (!new_as) new_as = ft.addr_space;
                                    if (is_arr) {
                                        a.mov_rm64(RAX, RBP, sc->locals[li].rbp_off);
                                        if (off > 0) a.add_ri64(RAX, (int32_t)off);
                                        emit_load(f.type_id, RAX, 0, new_as);
                                    } else {
                                        emit_load(f.type_id, RBP, sc->locals[li].rbp_off + (int32_t)off);
                                    }
                                    cur.pos += 3u;
                                    lhs = {f.type_id, true, 0, 0, new_as};
                                    cur_is_imm = false;
                                    has_runtime_lhs = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            // Fast-Path C (outlined): `arr_or_ptr[imm | local | local +/- imm]`
            if (cur.kind() == TK_IDENT && cur.kind(1) == TK_LBRACK && cur.ts->d_match) {
                if (try_gen_binop_arr_leaf(lhs)) {
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    break;
                }
            }
            // Fast-Path D: Direct global function call `foo(...)` from gen_binop (skips gen_unary + gen_postfix + gen_primary!)
            if (cur.kind() == TK_IDENT && cur.kind(1) == TK_LPAREN && cur.ts->d_match) {
                uint32_t rp = __ldg(cur.ts->d_match + cur.pos + 1u);
                if (rp != UINT32_MAX && rp < cur.end) {
                    uint8_t ka = (rp + 1u < cur.end) ? __ldg(cur.kinds + rp + 1u) : TK_EOF;
                    if (ka != TK_LBRACK && ka != TK_DOT && ka != TK_ARROW && ka != TK_LPAREN && ka != TK_INC && ka != TK_DEC) {
                        uint64_t fh = cur.tok_val();
                        const char* fnm = cur.tok_str();
                        uint32_t fnl = cur.tok_len();
                        // These calls need the target's builtin policy, including
                        // errno, local definitions and explicit symbol aliases.
                        bool math = false;
#ifdef GPUCC_ARCH_D_ONLY
                        math = (env->compile_flags & CF_AARCH64) && A64Fp::find(fh).op;
#endif
                        if (!math && find_local(fh, fnm, fnl) < 0) {
                            int32_t fsid = find_global_sym_cached(fh, fnm, fnl);
                            if (fsid >= 0 && env->syms[fsid].kind == SYM_FUNC) {
                                cur.pos++;
                                lhs = gen_call(env->syms[fsid].type_id, fsid, depth + 1);
                                cur_is_imm = false;
                                has_runtime_lhs = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (cur.kind() == TK_LPAREN && cur.ts->d_match && sp < 15) {
                const uint32_t* dm = cur.ts->d_match;
                uint32_t outer_rp = __ldg(dm + cur.pos);
                if (outer_rp != UINT32_MAX && outer_rp < cur.end && outer_rp > cur.pos + 1u) {
                    uint8_t ka = (outer_rp + 1u < cur.end) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
                    if (ka != TK_LBRACK && ka != TK_DOT && ka != TK_ARROW && ka != TK_LPAREN &&
                        ka != TK_INC && ka != TK_DEC && ka != TK_LBRACE) {
                        // O(1) Memo shortcut for pure compile-time boolean parenthesized expressions!
                        if (outer_rp > cur.pos + 16u) {
                            const ConstMemoEntry& m1 = sc->const_memo[memo_idx(cur.pos, outer_rp + 1u)];
                            if (m1.epoch == const_memo_epoch && m1.s == cur.pos && m1.e == outer_rp + 1u &&
                                m1.status == 1u && m1.is_bool_expr == 1u) {
                                cur_imm_ir = a.pos;
                                a.mov_ri32(RAX, (uint32_t)m1.val);
                                cur.pos = outer_rp + 1u;
                                lhs = {TID_I32, false, 0, 0};
                                cur_is_imm = true;
                                cur_imm = m1.val;
                                break;
                            }
                            const ConstMemoEntry& m2 = sc->const_memo[memo_idx(cur.pos + 1u, outer_rp)];
                            if (m2.epoch == const_memo_epoch && m2.s == cur.pos + 1u && m2.e == outer_rp &&
                                m2.status == 1u && m2.is_bool_expr == 1u) {
                                cur_imm_ir = a.pos;
                                a.mov_ri32(RAX, (uint32_t)m2.val);
                                cur.pos = outer_rp + 1u;
                                lhs = {TID_I32, false, 0, 0};
                                cur_is_imm = true;
                                cur_imm = m2.val;
                                break;
                            }
                            int64_t cv = 0;
                            uint32_t cast_tid = UINT32_MAX;
                            if (outer_rp > cur.pos + 32u &&
                                try_fold_large_int_cast_paren(cur.pos, outer_rp + 1u, cv, cast_tid)) {
                                cur_imm_ir = a.pos;
                                a.mov_ri64(RAX, (uint64_t)cv);
                                cur.pos = outer_rp + 1u;
                                lhs = {cast_tid, false, 0, 0};
                                if (env->types[cast_tid].size >= 4) {
                                    cur_is_imm = true;
                                    cur_imm = cv;
                                } else {
                                    cur_is_imm = false;
                                }
                                break;
                            }
                        }
                        uint32_t in_s = cur.pos + 1u, in_e = outer_rp;
                        while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN && __ldg(dm + in_s) == in_e - 1u) {
                            in_s++; in_e--;
                        }
                        uint8_t ik = __ldg(cur.kinds + in_s);
                        bool def_expr = (ik == TK_LPAREN || ik == TK_INT || ik == TK_CHAR || ik == TK_MINUS ||
                                         ik == TK_PLUS || ik == TK_TILDE || ik == TK_BANG || ik == TK_STAR || ik == TK_AMP);
                        if (!def_expr && ik == TK_IDENT) {
                            int32_t li = find_local(__ldg(cur.vals + in_s), cur.src + __ldg(cur.offs + in_s), __ldg(cur.lens + in_s));
                            if (li >= 0 && sc->locals[li].kind != 2) def_expr = true;
                        }
                        if (def_expr) {
                            uint32_t save_la = ((num_labels & 0xFFFFu) << 16) ^ (asm_seq & 0xFFFFu);
                            int64_t packed = (int64_t)(((uint64_t)save_la << 32) | (uint64_t)a.num_relocs);
                            stk[sp++] = {1, 0, 0, a.overflow ? (uint8_t)1u : (uint8_t)0u,
                                         cur.end, outer_rp, in_s, a.pos, packed};
                            cur.pos = in_s;
                            cur.end = in_e;
                            continue;
                        }
                    }
                }
            }
            lhs = gen_unary(depth + 1);
            cur_is_imm = false;
            has_runtime_lhs = true;
            break;
        }

        while (true) {
            uint8_t op = (cur.pos < cur.end) ? cur.kind() : TK_EOF;
            int prec = binop_prec_of(op);

            // Step 2A: Reduce pending binary ops with precedence >= prec (or all if prec < 3)
            while (sp > 0 && stk[sp - 1].kind == 0 && (prec < 3 || stk[sp - 1].prec >= prec)) {
                const BinFrame& f = stk[--sp];
                uint32_t rtid = ty_decay(*env, lhs.type_id);
                bool lhs_in_imm = (f.flags & 2u) != 0;
                bool lfloat     = (f.flags & 1u) != 0;
                if (lhs_in_imm) {
                    int64_t fv = 0; uint32_t ftid = 0;
                    if (cur_is_imm && try_fold_int_const(f.op, f.u0, f.imm, rtid, cur_imm, fv, ftid)) {
                        a.pos = cur_imm_ir;
                        a.mov_ri64(RAX, (uint64_t)fv);
                        lhs = {ftid, false, 0, 0};
                        cur_imm = fv;
                        continue;
                    }
                    a.mov_ri64(RCX, (uint64_t)f.imm);
                } else {
                    uint32_t imm_res_tid = 0;
                    if (!lfloat && cur_is_imm && cur_imm_ir == f.u2 && a.num_relocs == f.u3 && !a.overflow) {
                        uint32_t save_p = a.pos;
                        a.pos = f.u1;
                        if (try_emit_binary_op_imm_ni(f.op, f.u0, cur_imm, rtid, imm_res_tid)) {
                            lhs = {imm_res_tid, false, 0, 0};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            continue;
                        }
                        a.pos = save_p;
                    }
                    if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
                    else a.pop(RCX);
                }
                uint32_t res_tid = emit_binary_op_fast_ni(f.op, f.u0, rtid);
                lhs = {res_tid, false, 0, 0};
                cur_is_imm = false;
                has_runtime_lhs = true;
            }

            // Step 2B: Close opened parenthesized frame `kind == 1`
            if (sp > 0 && stk[sp - 1].kind == 1) {
                if (cur.pos >= cur.end) {
                    const BinFrame& f = stk[--sp];
                    cur.end = f.u0;
                    cur.pos = f.u1 + 1u;
                    continue;
                }
                if (prec < 3) {
                    const BinFrame& f = stk[--sp];
                    uint32_t saved_end = f.u0;
                    uint32_t outer_rp  = f.u1;
                    uint32_t in_s      = f.u2;
                    uint32_t ir_s      = f.u3;
                    uint32_t rel_s     = (uint32_t)((uint64_t)f.imm & 0xFFFFFFFFULL);
                    uint32_t save_la   = (uint32_t)((uint64_t)f.imm >> 32);
                    uint32_t cur_la    = ((num_labels & 0xFFFFu) << 16) ^ (asm_seq & 0xFFFFu);
                    if (op == TK_QUEST) {
                        lhs = gen_cond_tail(lhs, in_s, ir_s, rel_s, f.flags != 0, depth);
                        while (cur.match(TK_COMMA)) lhs = gen_assign(depth + 1);
                    } else if (op == TK_COMMA) {
                        while (cur.match(TK_COMMA)) lhs = gen_assign(depth + 1);
                    } else if (cur_la == save_la) {
                        a.pos = ir_s; a.num_relocs = rel_s; a.overflow = (f.flags != 0);
                        cur.pos = in_s;
                        lhs = gen_expr(depth + 1);
                    } else {
                        while (cur.pos < cur.end && (cur.kind() == TK_LAND || cur.kind() == TK_LOR)) {
                            bool is_and = (cur.kind() == TK_LAND);
                            cur.pos++;
                            uint32_t j_sc = emit_branch_cond(ty_decay(*env, lhs.type_id), is_and);
                            ExprVal rv = gen_binop(is_and ? 3 : 2, depth + 1);
                            uint32_t j_sc2 = emit_branch_cond(ty_decay(*env, rv.type_id), is_and);
                            a.mov_ri32(RAX, is_and ? 1 : 0);
                            uint32_t j_end = a.jmp_rel32();
                            a.patch_branch(j_sc, a.pos); a.patch_branch(j_sc2, a.pos);
                            a.mov_ri32(RAX, is_and ? 0 : 1);
                            a.patch_branch(j_end, a.pos);
                            lhs = {TID_I32, false, 0, 0};
                        }
                        if (cur.kind() == TK_QUEST) lhs = gen_cond_tail(lhs, in_s, ir_s, rel_s, f.flags != 0, depth);
                        while (cur.match(TK_COMMA)) lhs = gen_assign(depth + 1);
                    }
                    cur.end = saved_end;
                    cur.pos = outer_rp + 1u;
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    continue;
                }
            }

            // Step 2C: Top-level exit or `&&` / `||`
            if (sp == 0) {
                if (prec == 0 || prec < min_prec) break;
                if (op == TK_LAND) {
                    uint32_t lhs_tok_e = cur.pos;
                    cur.pos++;
                    uint32_t ltid = ty_decay(*env, lhs.type_id);
                    int64_t lcv = 0;
                    bool lknown = (lhs_known_bool >= 0);
                    if (lknown) lcv = lhs_known_bool;
                    else if (!has_runtime_lhs && cur_is_imm) { lcv = cur_imm; lknown = true; }
                    else if (!has_runtime_lhs && a.try_get_single_imm(lhs_ir_s, lcv)) lknown = true;
                    else if ((!has_runtime_lhs || is_kernel_model() || (lhs_tok_e - clause_tok_s <= 4u)) &&
                             if_cond_maybe_const(clause_tok_s, lhs_tok_e) &&
                             is_range_const_bool(clause_tok_s, lhs_tok_e, lcv)) lknown = true;
                    if (lknown && lcv == 0) {
                        if (!has_runtime_lhs) {
                            a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                            cur_imm_ir = a.pos;
                            a.mov_ri32(RAX, 0);
                            cur_is_imm = true; cur_imm = 0;
                        } else cur_is_imm = false;
                        skip_logical_rhs(TK_LAND);
                        lhs = {TID_I32, false, 0, 0};
                        lhs_known_bool = 0;
                        need_bool_norm = false;
                        clause_tok_s = cur.pos;
                        continue;
                    }
                    if (lknown && lcv != 0 && !has_runtime_lhs) {
                        a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                        lhs_tok_s = cur.pos;
                        clause_tok_s = cur.pos;
                        lhs = gen_binop(prec + 1, depth + 1);
                        lhs_known_bool = -1;
                        cur_is_imm = false;
                        need_bool_norm = true;
                        continue;
                    }
                    lhs_known_bool = -1;
                    need_bool_norm = false;
                    uint32_t j_false = emit_branch_cond(ltid, true);
                    clause_tok_s = cur.pos;
                    ExprVal rhs = gen_binop(prec + 1, depth + 1);
                    uint32_t j_false2 = emit_branch_cond(ty_decay(*env, rhs.type_id), true);
                    a.mov_ri32(RAX, 1);
                    uint32_t j_end = a.jmp_rel32();
                    a.patch_branch(j_false, a.pos);
                    a.patch_branch(j_false2, a.pos);
                    a.mov_ri32(RAX, 0);
                    a.patch_branch(j_end, a.pos);
                    lhs = {TID_I32, false, 0, 0};
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    continue;
                }
                if (op == TK_LOR) {
                    uint32_t lhs_tok_e = cur.pos;
                    cur.pos++;
                    uint32_t ltid = ty_decay(*env, lhs.type_id);
                    int64_t lcv = 0;
                    bool lknown = (lhs_known_bool >= 0);
                    if (lknown) lcv = lhs_known_bool;
                    else if (!has_runtime_lhs && cur_is_imm) { lcv = cur_imm; lknown = true; }
                    else if (!has_runtime_lhs && a.try_get_single_imm(lhs_ir_s, lcv)) lknown = true;
                    else if ((!has_runtime_lhs || is_kernel_model() || (lhs_tok_e - clause_tok_s <= 4u)) &&
                             if_cond_maybe_const(clause_tok_s, lhs_tok_e) &&
                             is_range_const_bool(clause_tok_s, lhs_tok_e, lcv)) lknown = true;
                    if (lknown && lcv != 0) {
                        if (!has_runtime_lhs) {
                            a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                            cur_imm_ir = a.pos;
                            a.mov_ri32(RAX, 1);
                            cur_is_imm = true; cur_imm = 1;
                        } else cur_is_imm = false;
                        skip_logical_rhs(TK_LOR);
                        lhs = {TID_I32, false, 0, 0};
                        lhs_known_bool = 1;
                        need_bool_norm = false;
                        clause_tok_s = cur.pos;
                        continue;
                    }
                    if (lknown && lcv == 0 && !has_runtime_lhs) {
                        a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                        lhs_tok_s = cur.pos;
                        clause_tok_s = cur.pos;
                        lhs = gen_binop(prec + 1, depth + 1);
                        lhs_known_bool = -1;
                        cur_is_imm = false;
                        need_bool_norm = true;
                        continue;
                    }
                    lhs_known_bool = -1;
                    need_bool_norm = false;
                    uint32_t j_true = emit_branch_cond(ltid, false);
                    clause_tok_s = cur.pos;
                    ExprVal rhs = gen_binop(prec + 1, depth + 1);
                    uint32_t j_true2 = emit_branch_cond(ty_decay(*env, rhs.type_id), false);
                    a.mov_ri32(RAX, 0);
                    uint32_t j_end = a.jmp_rel32();
                    a.patch_branch(j_true, a.pos);
                    a.patch_branch(j_true2, a.pos);
                    a.mov_ri32(RAX, 1);
                    a.patch_branch(j_end, a.pos);
                    lhs = {TID_I32, false, 0, 0};
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    continue;
                }
                lhs_known_bool = -1;
                need_bool_norm = false;
            }

            // Binary operator with prec >= 3
            cur.pos++;
            uint32_t ltid = ty_decay(*env, lhs.type_id);
            if (op==TK_SHL && cur_is_imm && cur_imm<0 && !env->types[ltid].is_unsigned)
                warnings |= env->warnings.enabled & AW_NEG_SHIFT;

            // Fast-Path 1: Direct Immediate-RHS leaf with next_prec <= prec (ZERO PUSH/POP!)
            {
                uint32_t imm_next = 0, rtid = 0; int64_t rval = 0;
                if (try_peek_imm_leaf(imm_next, rval, rtid)) {
                    uint8_t nk = (imm_next < cur.end) ? __ldg(cur.kinds + imm_next) : TK_EOF;
                    if (binop_prec_of(nk) <= prec) {
                        int64_t fv = 0; uint32_t ftid = 0;
                        if ((env->warnings.enabled & AW_SHIFT_OVERFLOW) && op==TK_SHL && cur_is_imm &&
                            cur_imm>0 && ty_is_int(env->types[ltid]) && !env->types[ltid].is_unsigned) {
                            unsigned width=env->types[ltid].size==8 ? 64 : 32;
                            if (rval>=0 && rval<width) {
                                uint64_t sign=1ull << (width-1-rval);
                                if ((uint64_t)cur_imm>sign ||
                                    ((uint64_t)cur_imm==sign && env->warnings.shift_level_two))
                                    warnings |= AW_SHIFT_OVERFLOW;
                            }
                        }
                        if (cur_is_imm && try_fold_int_const(op, ltid, cur_imm, rtid, rval, fv, ftid)) {
                            a.pos = cur_imm_ir;
                            a.mov_ri64(RAX, (uint64_t)fv);
                            cur.pos = imm_next;
                            lhs = {ftid, false, 0, 0};
                            cur_imm = fv;
                            continue;
                        }
                        if (try_emit_binary_op_imm_ni(op, ltid, rval, rtid, ftid)) {
                            cur.pos = imm_next;
                            lhs = {ftid, false, 0, 0};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            continue;
                        }
                    }
                }
            }

            // Fast-Path 2: Direct Local-Scalar-RHS leaf with next_prec <= prec (ZERO PUSH/POP!)
            if (!ty_is_float(env->types[ltid]) && env->types[ltid].kind != TY_I128 && env->types[ltid].kind != TY_U128) {
                uint32_t loc_next = 0, loc_tid = 0; int32_t loc_slot = 0;
                if (try_peek_local_scalar_leaf(loc_next, loc_slot, loc_tid)) {
                    uint8_t nk = (loc_next < cur.end) ? __ldg(cur.kinds + loc_next) : TK_EOF;
                    if (binop_prec_of(nk) <= prec) {
                        a.mov_rr64(RCX, RAX);
                        emit_load(loc_tid, RBP, loc_slot);
                        cur.pos = loc_next;
                        uint32_t res_tid = emit_binary_op_fast_ni(op, ltid, ty_decay(*env, loc_tid));
                        lhs = {res_tid, false, 0, 0};
                        cur_is_imm = false;
                        has_runtime_lhs = true;
                        continue;
                    }
                }
            }

            // General Path: push pending binary op onto iterative stack (or recurse if stack full)
            bool lfloat = ty_is_float(env->types[ltid]);
            if (sp < 15) {
                if (!lfloat && cur_is_imm && ty_is_int(env->types[ltid]) && env->types[ltid].size >= 4 && !a.overflow) {
                    a.pos = cur_imm_ir;
                    stk[sp++] = {0, op, (uint8_t)prec, 2u, ltid, 0, 0, 0, cur_imm};
                } else {
                    uint32_t push_ir = a.pos;
                    uint32_t push_rel = a.num_relocs;
                    if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
                    else a.push(RAX);
                    uint32_t after_push = a.pos;
                    stk[sp++] = {0, op, (uint8_t)prec, lfloat ? (uint8_t)1u : (uint8_t)0u, ltid, push_ir, after_push, push_rel, 0};
                    has_runtime_lhs = true;
                }
                goto fetch_operand;
            }
            if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
            else a.push(RAX);
            ExprVal rhs = gen_binop(prec + 1, depth + 1);
            uint32_t rtid = ty_decay(*env, rhs.type_id);
            if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
            else a.pop(RCX);
            lhs = {emit_binary_op_fast_ni(op, ltid, rtid), false, 0, 0};
            cur_is_imm = false;
            has_runtime_lhs = true;
        }

        if (need_bool_norm) {
            uint32_t j_zero = emit_branch_cond(ty_decay(*env, lhs.type_id), true);
            a.mov_ri32(RAX, 1);
            uint32_t j_end = a.jmp_rel32();
            a.patch_branch(j_zero, a.pos);
            a.mov_ri32(RAX, 0);
            a.patch_branch(j_end, a.pos);
            lhs = {TID_I32, false, 0, 0};
        }
        return lhs;
    }

    __device__ __noinline__ ExprVal gen_cond_tail(ExprVal c, uint32_t cond_s, uint32_t ir_s, uint32_t rel_s, bool ovf_s, int depth) {
        uint32_t qpos = cur.pos;
        cur.pos++; // consume '?'
        if (cur.kind()==TK_COLON) warnings |= env->warnings.enabled & AW_GNU;
        {
            int64_t cv = 0;
            bool is_const_c = a.try_get_single_imm(ir_s, cv) ||
                              ((is_kernel_model() || (qpos - cond_s <= 8u)) && is_range_pure_const(cond_s, qpos, cv));
            if (is_const_c) {
                a.pos = ir_s; a.num_relocs = rel_s; a.overflow = ovf_s;
                if (cv != 0) {
                    ExprVal tv;
                    if (cur.kind() == TK_COLON) { a.mov_ri64(RAX, (uint64_t)cv); tv = {TID_I64, false, 0, 0}; }
                    else tv = gen_expr(depth + 1);
                    cur.match(TK_COLON);
                    skip_dead_expr(TK_COMMA, TK_RPAREN);
                    return tv;
                } else {
                    skip_dead_expr(TK_COLON, TK_EOF);
                    cur.match(TK_COLON);
                    return gen_cond(depth + 1);
                }
            }
        }

        uint32_t j_false = emit_branch_cond(ty_decay(*env, c.type_id), true);
        ExprVal tv;
        if (cur.kind() == TK_COLON) {
            tv = c;
        } else {
            tv = gen_expr(depth + 1);
        }
        uint32_t ttid = ty_decay(*env, tv.type_id);
        cur.match(TK_COLON);

        uint32_t j_end = a.jmp_rel32();
        a.patch_branch(j_false, a.pos);
        ExprVal fv = gen_cond(depth + 1);
        uint32_t ftid = ty_decay(*env, fv.type_id);

        if (ttid!=ftid && env->types[ttid].kind==TY_ENUM && env->types[ftid].kind==TY_ENUM)
            warnings |= env->warnings.enabled & AW_ENUM_TERNARY;
        uint32_t res_tid = ttid;
        if (env->types[ttid].kind == TY_VOID || env->types[ftid].kind == TY_VOID) {
            res_tid = TID_VOID;
        } else if (ttid!=ftid && ((ty_is_arith(env->types[ttid]) && ty_is_arith(env->types[ftid])) ||
                                   a64_wide_int(*env,env->types[ttid]) || a64_wide_int(*env,env->types[ftid]))) {
            if (a64_wide_int(*env,env->types[ttid]) || a64_wide_int(*env,env->types[ftid]))
                res_tid=(env->types[ttid].kind==TY_U128 || env->types[ftid].kind==TY_U128) ? TID_U128 : TID_I128;
            else res_tid = ty_usual_arith(*env, ttid, ftid);
            if (ftid != res_tid) emit_cast(ftid, res_tid);
            if (ttid != res_tid) {
                uint32_t j_skip_fix = a.jmp_rel32();
                a.patch_branch(j_end, a.pos);
                emit_cast(ttid, res_tid);
                a.patch_branch(j_skip_fix, a.pos);
                return {res_tid, false, 0, 0};
            }
        } else if (env->types[ttid].kind == TY_PTR && env->types[ftid].kind != TY_PTR) {
            res_tid = ttid;
        } else if (env->types[ftid].kind == TY_PTR && env->types[ttid].kind != TY_PTR) {
            res_tid = ftid;
        }
        a.patch_branch(j_end, a.pos);
        return {res_tid, false, 0, 0};
    }

    __device__ __forceinline__ ExprVal gen_cond(int depth) {
        uint32_t cond_s = cur.pos;
        uint32_t ir_s = a.pos, rel_s = a.num_relocs; bool ovf_s = a.overflow;
        ExprVal c = gen_binop(1, depth + 1);
        if (cur.kind() != TK_QUEST) return c;
        return gen_cond_tail(c, cond_s, ir_s, rel_s, ovf_s, depth);
    }

    __device__ __noinline__ ExprVal gen_assign(int depth) {
        if (expression_too_deep(depth)) return {TID_I32, false, 0, 0};
        // Arch E Fast-Path: direct stack-local scalar assignment `x = rhs` / `(x) = rhs` / `x op= rhs` / `(x) op= rhs`!
        // Zero rewind, zero IR_LEA [RBP+slot], zero outer PUSH/POP -> unlocks RegAlloc for EVERY local!
        {
            uint32_t id_pos = UINT32_MAX, op_pos = UINT32_MAX;
            uint8_t k0 = cur.kind();
            if (k0 == TK_IDENT) {
                uint8_t k1 = cur.kind(1);
                if (k1 >= TK_ASSIGN && k1 <= TK_OR_ASSIGN) { id_pos = cur.pos; op_pos = cur.pos + 1u; }
            } else if (k0 == TK_LPAREN && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_RPAREN) {
                uint8_t k3 = cur.kind(3);
                if (k3 >= TK_ASSIGN && k3 <= TK_OR_ASSIGN) { id_pos = cur.pos + 1u; op_pos = cur.pos + 3u; }
            }
            if (id_pos != UINT32_MAX) {
                uint8_t op = __ldg(cur.kinds + op_pos);
                int32_t li = find_local(__ldg(cur.vals + id_pos), cur.src + __ldg(cur.offs + id_pos), __ldg(cur.lens + id_pos));
                if (li >= 0 && sc->locals[li].kind == 0) {
                    uint32_t ltid = sc->locals[li].type_id;
                    const TypeRec& lt = env->types[ltid];
                    if (!lt.is_atomic && !ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                        lt.kind != TY_FUNC && lt.kind != TY_VOID) {
                        if (sc->locals[li].known_kind == 1 || sc->locals[li].known_kind == 2) {
                            sc->locals[li].known_kind = 0;
                            const_memo_epoch++;
                        }
                        int32_t slot = sc->locals[li].rbp_off;
                        cur.pos = op_pos + 1u; // consume ident (and optional parens) + assign op
                        if (op == TK_ASSIGN) {
                            uint32_t rs = cur.pos;
                            ExprVal rhs{TID_I32, false, 0, 0};
                            bool fast_imm = false, fast_loc = false;
                            int64_t r_iv = 0; uint32_t r_next = 0, r_tid = 0; int32_t r_slot = 0;
                            if (try_peek_imm_leaf(r_next, r_iv, r_tid)) {
                                uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                    a.mov_ri64(RAX, (uint64_t)r_iv);
                                    cur.pos = r_next;
                                    rhs = {r_tid, false, 0, 0};
                                    fast_imm = true;
                                }
                            }
                            if (!fast_imm && try_peek_local_scalar_leaf(r_next, r_slot, r_tid)) {
                                uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                    emit_load(r_tid, RBP, r_slot);
                                    cur.pos = r_next;
                                    rhs = {r_tid, true, 0, 0};
                                    fast_loc = true;
                                }
                            }
                            uint32_t rhs_ir_s = a.pos;
                            if (!fast_imm && !fast_loc && (env->compile_flags & CF_NO_SSE) && ty_is_int(lt)) {
                                uint32_t ce = scan_expr_end(cur.pos, true);
                                if (ce > cur.pos && try_emit_const_fp_as_int(cur.pos, ce, ltid)) {
                                    cur.pos = ce;
                                    rhs = {ltid, false, 0, 0};
                                    fast_loc = true;
                                }
                            }
                            if (!fast_imm && !fast_loc) {
                                rhs = gen_assign(depth + 1);
                            }
                            uint32_t re = cur.pos;
                            if (branch_depth == 0 && !ty_is_float(lt)) {
                                int64_t rcv = r_iv;
                                bool known = fast_imm;
                                if (!known && !fast_loc) {
                                    known = a.try_get_single_imm(rhs_ir_s, rcv) ||
                                            (re - rs <= 48u && is_kernel_model() && is_range_const_bool(rs, re, rcv));
                                }
                                if (known) {
                                    sc->locals[li].known_kind = 1;
                                    sc->locals[li].enum_val = stored_const(lt, rcv);
                                    register_const_local((uint32_t)li);
                                }
                            }
                            uint32_t rtid = ty_decay(*env, rhs.type_id);
                            implicit_cast(rtid, ltid);
                            emit_store(ltid, RBP, slot);
                            return {ltid, false, 0, 0};
                        }
                        // Compound assignment `x op= rhs` directly on [RBP + slot]!
                        emit_load(ltid, RBP, slot);
                        bool lfloat = ty_is_float(lt);
                        uint8_t binop = TK_PLUS;
                        switch (op) {
                            case TK_MUL_ASSIGN: binop = TK_STAR; break;
                            case TK_DIV_ASSIGN: binop = TK_SLASH; break;
                            case TK_MOD_ASSIGN: binop = TK_PERCENT; break;
                            case TK_ADD_ASSIGN: binop = TK_PLUS; break;
                            case TK_SUB_ASSIGN: binop = TK_MINUS; break;
                            case TK_SHL_ASSIGN: binop = TK_SHL; break;
                            case TK_SHR_ASSIGN: binop = TK_SHR; break;
                            case TK_AND_ASSIGN: binop = TK_AMP; break;
                            case TK_XOR_ASSIGN: binop = TK_CARET; break;
                            case TK_OR_ASSIGN:  binop = TK_PIPE; break;
                        }
                        if (!lfloat && lt.kind != TY_I128 && lt.kind != TY_U128) {
                            uint32_t imm_next = 0, rtid_f = 0, res_tid_f = 0; int64_t rval_f = 0;
                            if (try_peek_imm_leaf(imm_next, rval_f, rtid_f)) {
                                uint8_t nk = (imm_next < cur.end) ? __ldg(cur.kinds + imm_next) : TK_EOF;
                                if ((nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) &&
                                    try_emit_binary_op_imm_ni(binop, ltid, rval_f, rtid_f, res_tid_f)) {
                                    cur.pos = imm_next;
                                    if (op == TK_AND_ASSIGN && branch_depth == 0 && rval_f == 0) {
                                        sc->locals[li].known_kind = 1;
                                        sc->locals[li].enum_val   = 0;
                                        register_const_local((uint32_t)li);
                                    }
                                    emit_cast(res_tid_f, ltid);
                                    emit_store(ltid, RBP, slot);
                                    return {ltid, false, 0, 0};
                                }
                            }
                            uint32_t loc_next = 0, loc_tid = 0; int32_t loc_slot = 0;
                            if (try_peek_local_scalar_leaf(loc_next, loc_slot, loc_tid)) {
                                uint8_t nk = (loc_next < cur.end) ? __ldg(cur.kinds + loc_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                    a.mov_rr64(RCX, RAX);
                                    emit_load(loc_tid, RBP, loc_slot);
                                    cur.pos = loc_next;
                                    uint32_t res_tid = emit_binary_op_fast_ni(binop, ltid, ty_decay(*env, loc_tid));
                                    emit_cast(res_tid, ltid);
                                    emit_store(ltid, RBP, slot);
                                    return {ltid, false, 0, 0};
                                }
                            }
                        }
                        if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
                        else a.push(RAX);

                        uint32_t rs = cur.pos;
                        ExprVal rhs = gen_assign(depth + 1);
                        uint32_t re = cur.pos;
                        if (op == TK_AND_ASSIGN && branch_depth == 0 && !lfloat && is_kernel_model()) {
                            int64_t rcv = 0;
                            if (is_range_const_bool(rs, re, rcv) && rcv == 0) {
                                sc->locals[li].known_kind = 1;
                                sc->locals[li].enum_val   = 0;
                                register_const_local((uint32_t)li);
                            }
                        }
                        uint32_t rtid = ty_decay(*env, rhs.type_id);

                        if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
                        else a.pop(RCX);

                        uint32_t res_tid = emit_binary_op_fast_ni(binop, ltid, rtid);
                        emit_cast(res_tid, ltid);
                        emit_store(ltid, RBP, slot);
                        return {ltid, false, 0, 0};
                    }
                }
            }
        }

        uint32_t save_pos  = cur.pos;
        uint32_t save_code = a.pos;
        uint32_t save_rel  = a.num_relocs;
        bool     save_ovf  = a.overflow;

        ExprVal lhs = gen_binop(1, depth + 1);
        if (cur.kind() == TK_QUEST) lhs = gen_cond_tail(lhs, save_pos, save_code, save_rel, save_ovf, depth);
        uint8_t op = cur.kind();
        if (op < TK_ASSIGN || op > TK_OR_ASSIGN) return lhs;

        // Zero-rewind Arch D fast-path: pop trailing load `[RAX+0]` (or keep agg addr in RAX) -> 0 double-parsing!
        ExprVal lv = lhs;
        const TypeRec& lht = env->types[lhs.type_id];
        bool zero_rw = false;
        if (lhs.is_lval && lhs.bit_width == 0 && !a.overflow) {
            if (ty_is_agg(lht)) {
                zero_rw = true; // aggregate lvalue already leaves address in RAX!
            } else if (lht.kind != TY_ARRAY && lht.kind != TY_VA_LIST && lht.kind != TY_FUNC &&
                       a.try_pop_rax_load(save_code)) {
                zero_rw = true;
            }
        }
        if (!zero_rw) {
            // Fallback (bitfields, Arch C, or parenthesized local): rewind and compute lvalue address cleanly!
            uint64_t pt_rw0 = prof ? clock64() : 0ULL;
            cur.pos = save_pos;
            a.pos = save_code;
            a.num_relocs = save_rel;
            lv = gen_addr(depth + 1);
            if (prof) { prof->clk_assign_rw += (clock64() - pt_rw0); prof->cnt_assign_rw++; }
        }
        cur.pos++; // consume assignment operator
        a.push(RAX); // save lvalue address on stack

        if (op == TK_ASSIGN) {
            ExprVal rhs{TID_I32, false, 0, 0};
            bool fp_folded = false;
            if ((env->compile_flags & CF_NO_SSE) && ty_is_int(env->types[lv.type_id])) {
                uint32_t ce = scan_expr_end(cur.pos, true);
                if (ce > cur.pos && try_emit_const_fp_as_int(cur.pos, ce, lv.type_id)) {
                    cur.pos = ce;
                    rhs = {lv.type_id, false, 0, 0};
                    fp_folded = true;
                }
            }
            if (!fp_folded) rhs = gen_assign(depth + 1);
            uint32_t rtid = ty_decay(*env, rhs.type_id);
            if (!ty_is_agg(env->types[lv.type_id]) || env->types[lv.type_id].kind == TY_I128 || env->types[lv.type_id].kind == TY_U128) implicit_cast(rtid, lv.type_id);
            a.pop(RCX); // lvalue addr
            if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
            else emit_store(lv.type_id, RCX, 0, lv.addr_space);
            if (ty_is_agg(env->types[lv.type_id])) a.mov_rr64(RAX, RCX);
            return {lv.type_id, false, 0, 0};
        }

#ifdef GPUCC_ARCH_D_ONLY
        if (env->types[lv.type_id].is_atomic) {
            ExprVal rhs=gen_assign(depth+1);
            const TypeRec& t=env->types[lv.type_id];
            if (t.kind==TY_PTR) emit_atomic_offset(t,rhs.type_id);
            else {
                if (!ty_is_int(env->types[rhs.type_id])) err_code=-102;
                emit_cast(rhs.type_id,lv.type_id);
            }
            return emit_atomic_update(lv.type_id,op);
        }
#endif
        // Compound assignment: += -= *= /= %= <<= >>= &= ^= |=
        // Load current LHS value from [rsp] (addr)
        a.mov_rm64(RAX, RSP, 0);
        emit_load(lv.type_id, RAX, 0, lv.addr_space);
        if (lv.bit_width > 0) emit_bitfield_extract(lv.type_id, lv.bit_off, lv.bit_width);

        bool lfloat = ty_is_float(env->types[lv.type_id]);
        if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
        else a.push(RAX);

        ExprVal rhs = gen_assign(depth + 1);
        uint32_t rtid = ty_decay(*env, rhs.type_id);

        if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
        else a.pop(RCX);

        uint8_t binop = TK_PLUS;
        switch (op) {
            case TK_MUL_ASSIGN: binop = TK_STAR; break;
            case TK_DIV_ASSIGN: binop = TK_SLASH; break;
            case TK_MOD_ASSIGN: binop = TK_PERCENT; break;
            case TK_ADD_ASSIGN: binop = TK_PLUS; break;
            case TK_SUB_ASSIGN: binop = TK_MINUS; break;
            case TK_SHL_ASSIGN: binop = TK_SHL; break;
            case TK_SHR_ASSIGN: binop = TK_SHR; break;
            case TK_AND_ASSIGN: binop = TK_AMP; break;
            case TK_XOR_ASSIGN: binop = TK_CARET; break;
            case TK_OR_ASSIGN:  binop = TK_PIPE; break;
        }
        uint32_t res_tid = emit_binary_op(binop, lv.type_id, rtid);
        emit_cast(res_tid, lv.type_id);
        a.pop(RCX); // lvalue addr
        if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
        else emit_store(lv.type_id, RCX, 0, lv.addr_space);
        return {lv.type_id, false, 0, 0};
    }

    __device__ __forceinline__ ExprVal gen_expr(int depth) {
        ExprVal v = gen_assign(depth + 1);
        while (cur.match(TK_COMMA)) {
            v = gen_assign(depth + 1);
        }
        return v;
    }

    // ---- Local Aggregate / Scalar / Designated Initializer Codegen ----
    __device__ __noinline__ void emit_zero_stack(int32_t rbp_off, uint32_t sz) {
        if (sz == 0) return;
        if (sz <= 32) {
            a.xor_rr32(RAX, RAX);
            uint32_t off = 0;
            while (off + 8 <= sz) { a.mov_mr64(RBP, rbp_off + (int32_t)off, RAX); off += 8; }
            while (off + 4 <= sz) { a.mov_mr32(RBP, rbp_off + (int32_t)off, RAX); off += 4; }
            while (off < sz) { a.mov_mr8(RBP, rbp_off + (int32_t)off, RAX); off++; }
        } else {
            a.push(RDI); a.push(RCX);
            a.lea(RDI, RBP, rbp_off, sz);
            a.xor_rr32(RAX, RAX);
            a.mov_ri64(RCX, sz);
            a.rep_stosb();
            a.pop(RCX); a.pop(RDI);
        }
    }

    __device__ __noinline__ void gen_local_init(uint32_t tid, int32_t base_rbp_off, bool zero_done, int depth) {
        if (expression_too_deep(depth)) return;
        // Strip C99 compound literal prefix `(raw_spinlock_t){...}` and parenthesized `((kernel_cap_t){...})`!
        // ONLY when initializing an aggregate/array AND the compound literal is the ENTIRE initializer (no trailing `.field` or binary ops!).
        const TypeRec& t = env->types[tid];
        int clit_parens = 0;
        if (cur.kind() == TK_LPAREN && (ty_is_agg(t) || t.kind == TY_ARRAY)) {
            TokCursor probe{cur.ts, cur.pos, cur.end, cur.dscr};
            LocalTypedefTable lt_c = get_ltabs();
            int np = 0;
            while (probe.kind() == TK_LPAREN) {
                TokCursor tp{probe.ts, probe.pos + 1, probe.end, probe.dscr};
                if (is_type_start(tp, *env, &lt_c)) {
                    probe.pos++;
                    uint32_t ctid = parse_type_name(probe, *env, depth + 1, &lt_c);
                    if (probe.match(TK_RPAREN) && probe.kind() == TK_LBRACE) {
                        uint32_t lb_pos = probe.pos;
                        probe.skip_balanced(TK_LBRACE, TK_RBRACE);
                        bool ok_p = true;
                        for (int pk = 0; pk < np; pk++) {
                            if (!probe.match(TK_RPAREN)) { ok_p = false; break; }
                        }
                        uint8_t ak = probe.kind();
                        if (ok_p && (ak == TK_COMMA || ak == TK_RBRACE || ak == TK_SEMI || ak == TK_EOF) &&
                            ctid < env->max_types && env->types[ctid].kind == t.kind &&
                            (t.kind == TY_ARRAY || env->types[ctid].size == t.size)) {
                            cur.pos = lb_pos;
                            clit_parens = np;
                        }
                    }
                    break;
                }
                probe.pos++;
                np++;
            }
        }

        if (t.kind == TY_ARRAY && cur.kind() == TK_STR && ty_is_int(env->types[t.base]) &&
            env->types[t.base].size == env->types[string_tid(cur, *env)].size) {
            if (!zero_done) emit_zero_stack(base_rbp_off, t.size);
            uint32_t slen = 0;
            uint32_t roff = emit_string_to_rodata(cur, *env, slen);
            if (t.size && slen == t.size + env->types[t.base].size)
                warnings |= env->warnings.enabled & AW_UNTERM;
            uint32_t copy_n = (slen < t.size) ? slen : t.size;
            a.push(RDI); a.push(RSI); a.push(RCX);
            a.lea_rip_reloc(RSI, roff, 0, REL_RODATA);
            a.lea(RDI, RBP, base_rbp_off, t.size ? t.size : 8);
            a.mov_ri64(RCX, copy_n);
            a.rep_movsb();
            a.pop(RCX); a.pop(RSI); a.pop(RDI);
            return;
        }

        if (cur.kind() == TK_LBRACE) {
            if (!zero_done && t.size > 0) emit_zero_stack(base_rbp_off, t.size);
            cur.pos++;
            if (cur.kind()==TK_RBRACE) warnings |= env->warnings.enabled & AW_C2X;
            // In a braced aggregate, a lone integer zero initializes the
            // first scalar through any elided braces. The rest is already
            // zero. In particular, do not copy an entire nested struct
            // from address zero. Re-zero an explicitly repeated subobject.
            if ((env->compile_flags & CF_AARCH64) &&
                (t.kind==TY_ARRAY || t.kind==TY_STRUCT || t.kind==TY_UNION) &&
                cur.kind()==TK_INT && !cur.tok_val() &&
                (cur.kind(1)==TK_RBRACE || (cur.kind(1)==TK_COMMA && cur.kind(2)==TK_RBRACE))) {
                if (zero_done && t.size) emit_zero_stack(base_rbp_off,t.size);
                cur.pos += cur.kind(1)==TK_COMMA ? 3 : 2;
                while (clit_parens>0 && cur.match(TK_RPAREN)) --clit_parens;
                return;
            }
            uint64_t seen_elements = 0;
            auto mark_init = [&](unsigned index) {
                if ((env->warnings.enabled & AW_OVERRIDE) && index<64) {
                    uint64_t bit = 1ull << index;
                    if (seen_elements & bit) warnings |= AW_OVERRIDE;
                    seen_elements |= bit;
                }
            };
            if (t.kind == TY_ARRAY) {
                uint32_t esz = env->types[t.base].size;
                uint32_t idx = 0;
                while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
                    uint32_t range_hi = UINT32_MAX;
                    if (cur.kind() == TK_LBRACK) {
                        cur.pos++;
                        idx = (uint32_t)parse_const_expr(cur, *env, 0);
                        if (cur.match(TK_ELLIPSIS)) range_hi = (uint32_t)parse_const_expr(cur, *env, 0);
                        cur.match(TK_RBRACK);
                        if (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) {
                            int32_t cur_off = base_rbp_off + (int32_t)(idx * esz);
                            uint32_t cur_tid = t.base;
                            while (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) {
                                if (cur.match(TK_DOT) && cur.kind() == TK_IDENT) {
                                    FieldRec sf{}; uint32_t sex = 0;
                                    if (tu_find_field(*env, cur.ts->d_src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), sf, sex)) {
                                        cur_off += (int32_t)(sf.offset + sex); cur_tid = sf.type_id;
                                    }
                                    cur.pos++;
                                } else if (cur.match(TK_LBRACK)) {
                                    uint32_t si = (uint32_t)parse_const_expr(cur, *env, 0);
                                    cur.match(TK_RBRACK);
                                    if (env->types[cur_tid].kind == TY_ARRAY) {
                                        cur_tid = env->types[cur_tid].base;
                                        cur_off += (int32_t)(si * env->types[cur_tid].size);
                                    }
                                }
                            }
                            cur.match(TK_ASSIGN);
                            gen_local_init(cur_tid, cur_off, true, depth + 1);
                            idx++;
                            if (!cur.match(TK_COMMA)) break;
                            continue;
                        }
                        cur.match(TK_ASSIGN);
                    }
                    if (range_hi != UINT32_MAX && range_hi >= idx) {
                        for (unsigned j=idx; j<=range_hi && j<64; ++j) mark_init(j);
                        uint32_t save_v = cur.pos, after_v = save_v;
                        uint32_t lim = (range_hi < t.array_len) ? range_hi : (t.array_len ? t.array_len - 1 : 0);
                        for (uint32_t ri = idx; ri <= lim && ri < idx + 256u; ri++) {
                            cur.pos = save_v;
                            gen_local_init(t.base, base_rbp_off + (int32_t)(ri * esz), true, depth + 1);
                            after_v = cur.pos;
                        }
                        if (after_v == save_v) {
                            if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                            else gen_assign(depth + 1);
                        } else cur.pos = after_v;
                        idx = range_hi + 1;
                        if (!cur.match(TK_COMMA)) break;
                        continue;
                    }
                    if (idx < t.array_len) {
                        mark_init(idx);
                        gen_local_init(t.base, base_rbp_off + (int32_t)(idx * esz), true, depth + 1);
                    } else {
                        if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                        else gen_assign(depth + 1);
                    }
                    idx++;
                    if (!cur.match(TK_COMMA)) break;
                }
            } else if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
                uint32_t fidx = 0;
                bool positional = t.kind == TY_STRUCT && (env->warnings.enabled & AW_MISSING_FIELDS) &&
                    !(cur.kind()==TK_INT && !cur.tok_val() &&
                      (cur.kind(1)==TK_RBRACE || (cur.kind(1)==TK_COMMA && cur.kind(2)==TK_RBRACE)));
                while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
                    if (cur.kind() == TK_DOT) {
                        positional = false;
                        cur.pos++;
                        FieldRec df{}; uint32_t dex = 0;
                        bool found_f = false, direct_f = false;
                        if (cur.kind() == TK_IDENT) {
                            for (uint32_t k = 0; k < t.members_count; k++) {
                                const FieldRec& cf = env->fields[t.members_start + k];
                                if (!cf.is_anon && cf.name_hash == cur.tok_val() && cf.name_len == cur.tok_len() &&
                                    dev_streq(tu_str_ptr(*env, cur.ts->d_src, cf.name_off), cf.name_len, cur.tok_str(), cur.tok_len())) {
                                    fidx = k; df = cf; dex = 0; found_f = true; direct_f = true; break;
                                }
                            }
                            if (!found_f) {
                                found_f = tu_find_field(*env, cur.ts->d_src, tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), df, dex);
                            }
                            cur.pos++;
                        }
                        if (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK || (found_f && !direct_f)) {
                            int32_t cur_off = base_rbp_off + (found_f ? (int32_t)(df.offset + dex) : 0);
                            uint32_t cur_tid = found_f ? df.type_id : TID_I32;
                            uint8_t bw = found_f ? df.bit_width : 0;
                            uint8_t bo = found_f ? df.bit_offset : 0;
                            while (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) {
                                if (cur.match(TK_DOT) && cur.kind() == TK_IDENT) {
                                    FieldRec sf{}; uint32_t sex = 0;
                                    if (tu_find_field(*env, cur.ts->d_src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), sf, sex)) {
                                        cur_off += (int32_t)(sf.offset + sex); cur_tid = sf.type_id; bw = sf.bit_width; bo = sf.bit_offset;
                                    }
                                    cur.pos++;
                                } else if (cur.match(TK_LBRACK)) {
                                    uint32_t si = (uint32_t)parse_const_expr(cur, *env, 0);
                                    cur.match(TK_RBRACK);
                                    if (env->types[cur_tid].kind == TY_ARRAY) {
                                        cur_tid = env->types[cur_tid].base;
                                        cur_off += (int32_t)(si * env->types[cur_tid].size);
                                        bw = 0; bo = 0;
                                    }
                                }
                            }
                            cur.match(TK_ASSIGN);
                            if (found_f) {
                                if (bw > 0) {
                                    ExprVal ev = gen_assign(depth + 1);
                                    emit_cast(ty_decay(*env, ev.type_id), cur_tid);
                                    a.lea(RCX, RBP, cur_off, env->types[cur_tid].size ? env->types[cur_tid].size : 8);
                                    emit_bitfield_store(cur_tid, RCX, bo, bw);
                                } else {
                                    gen_local_init(cur_tid, cur_off, true, depth + 1);
                                }
                            } else {
                                if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                                else gen_assign(depth + 1);
                            }
                            if (!cur.match(TK_COMMA)) break;
                            continue;
                        }
                        cur.match(TK_ASSIGN);
                    }
                    // Unnamed bit-fields do not consume positional initializers.
                    while (fidx < t.members_count) {
                        const FieldRec& field = env->fields[t.members_start + fidx];
                        if (field.pad != 2 && (!field.bit_width || field.name_len)) break;
                        ++fidx;
                    }
                    if (fidx < t.members_count) {
                        mark_init(t.kind==TY_UNION ? 0 : fidx);
                        const FieldRec& f = env->fields[t.members_start + fidx];
                        if (f.bit_width > 0) {
                            ExprVal ev = gen_assign(depth + 1);
                            emit_cast(ty_decay(*env, ev.type_id), f.type_id);
                            a.lea(RCX, RBP, base_rbp_off + (int32_t)f.offset, env->types[f.type_id].size ? env->types[f.type_id].size : 8);
                            emit_bitfield_store(f.type_id, RCX, f.bit_offset, f.bit_width);
                        } else {
                            gen_local_init(f.type_id, base_rbp_off + (int32_t)f.offset, true, depth + 1);
                        }
                        fidx++;
                    } else {
                        if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                        else gen_assign(depth + 1);
                    }
                    if (!cur.match(TK_COMMA)) break;
                }
                if (positional && fidx) {
                    for (; fidx<t.members_count; ++fidx) {
                        const FieldRec& f = env->fields[t.members_start + fidx];
                        if (f.name_len && env->types[f.type_id].size) {
                            warnings |= AW_MISSING_FIELDS;
                            break;
                        }
                    }
                }
            } else {
                if (cur.kind() != TK_RBRACE) {
                    ExprVal ev = gen_assign(depth + 1);
                    emit_cast(ty_decay(*env, ev.type_id), tid);
                    emit_store(tid, RBP, base_rbp_off);
                }
            }
            cur.match(TK_RBRACE);
            while (clit_parens > 0 && cur.match(TK_RPAREN)) clit_parens--;
            return;
        }

        // Scalar or struct copy initialization
        if ((env->compile_flags & CF_NO_SSE) && ty_is_int(t)) {
            uint32_t ce = scan_expr_end(cur.pos, true);
            if (ce > cur.pos && try_emit_const_fp_as_int(cur.pos, ce, tid)) {
                cur.pos = ce;
                emit_store(tid, RBP, base_rbp_off);
                return;
            }
        }
        ExprVal ev = gen_assign(depth + 1);
        uint32_t etid = ty_decay(*env, ev.type_id);
        if (!ty_is_agg(t) || t.kind == TY_I128 || t.kind == TY_U128) implicit_cast(etid, tid);
        emit_store(tid, RBP, base_rbp_off);
    }

    // ---- Local Declaration Parser inside Function Bodies ----
    // O(N) fast counter & emitter for large static local integer array initializers (e.g. FFmpeg xpmdec.c TIMES256(0) 75K toks!)
    __device__ __noinline__ bool try_count_static_int_array_fast(uint32_t& out_cnt) const {
        const uint32_t* dm = cur.ts->d_match;
        if (!dm || cur.kind() != TK_LBRACE) return false;
        uint32_t rb = __ldg(dm + cur.pos);
        if (rb == UINT32_MAX || rb >= cur.end || (rb - cur.pos) < 64u) return false;
        uint32_t p = cur.pos + 1u;
        uint32_t cur_idx = 0u, max_len = 0u;
        while (p < rb) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LBRACK) {
                uint32_t rbr = __ldg(dm + p);
                if (rbr == UINT32_MAX || rbr >= rb || rbr <= p + 1u) return false;
                int64_t iv = 0;
                if (try_eval_fast_const(p + 1u, rbr, iv) != 1 || iv < 0 || iv > 65536LL) return false;
                cur_idx = (uint32_t)iv;
                p = rbr + 1u;
                if (p < rb && __ldg(cur.kinds + p) == TK_ASSIGN) p++;
            } else if (k == TK_DOT || k == TK_LBRACE) {
                return false;
            }
            if (p >= rb) break;
            // Skip value expression to top-level `,` or `rb` using O(1) d_match jumps!
            int pd = 0, bd = 0, sd = 0;
            while (p < rb) {
                uint8_t vk = __ldg(cur.kinds + p);
                if (vk == TK_LPAREN || vk == TK_LBRACE || vk == TK_LBRACK) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < rb) { p = m + 1u; continue; }
                    if (vk == TK_LPAREN) pd++; else if (vk == TK_LBRACE) bd++; else sd++;
                } else if (vk == TK_RPAREN) pd--;
                else if (vk == TK_RBRACE) bd--;
                else if (vk == TK_RBRACK) sd--;
                else if (vk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) break;
                p++;
            }
            cur_idx++;
            if (cur_idx > max_len) max_len = cur_idx;
            if (p < rb && __ldg(cur.kinds + p) == TK_COMMA) p++;
        }
        out_cnt = max_len;
        return true;
    }

    // Fast iterative Shunting-Yard double evaluator for static float/Q30 table initializers (e.g. FFmpeg ps_tableinit!)
    // and compile-time constant FP->int expressions under -mgeneral-regs-only (Linux hid-magicmouse / tuner-*).
    // Tracks integer vs. floating-point value tags so integer subexpressions (e.g. `1 / 2`) use exact integer
    // semantics and width-specific integer casts truncate or fail closed accurately.
    __device__ __noinline__ bool try_eval_fast_const_fp(uint32_t s, uint32_t e, double& out_d, bool* out_saw_float = nullptr) const {
        struct FpVal { double d; int64_t iv; bool is_fp; bool is_u; };
        FpVal vst[24];
        // ost: 0='(', 1='+', 2='-', 3='*', 4='/', 200=u+, 201=u-,
        //      202=i8, 203=u8, 204=i16, 205=u16, 206=i32, 207=u32, 208=i64, 209=u64, 210=f32, 211=f64
        uint8_t ost[24];
        vst[0] = {0.0, 0, false, false}; ost[0] = 0u;
        int vsp = 0, osp = 0;
        bool expect_val = true;
        bool saw_float = false;
        auto prec = [](uint8_t op) -> int {
            if (op >= 200u) return 4;
            if (op == 3u || op == 4u) return 3;
            if (op == 1u || op == 2u) return 2;
            return 0;
        };
        auto to_double = [](const FpVal& x) -> double {
            if (x.is_fp) return x.d;
            return x.is_u ? (double)(uint64_t)x.iv : (double)x.iv;
        };
        auto apply_top = [&]() -> bool {
            uint8_t op = ost[--osp];
            if (op >= 200u) {
                if (vsp < 1) return false;
                FpVal& x = vst[vsp - 1];
                if (op == 200u) return true;
                if (op == 201u) {
                    if (x.is_fp) { x.d = -x.d; return true; }
                    if (x.is_u || x.iv == INT64_MIN) return false;
                    x.iv = -x.iv; x.d = (double)x.iv; return true;
                }
                if (op == 210u) { double v = (double)(float)to_double(x); x = {v, 0, true, false}; return true; }
                if (op == 211u) { double v = to_double(x); x = {v, 0, true, false}; return true; }
                // Integer cast: exact truncation for integer inputs; range-checked conversion for FP inputs
                if (!x.is_fp) {
                    uint64_t u = (uint64_t)x.iv;
                    if (op == 202u) { int64_t r = (int8_t)u;  x = {(double)r, r, false, false}; return true; }
                    if (op == 203u) { int64_t r = (uint8_t)u; x = {(double)r, r, false, false}; return true; }
                    if (op == 204u) { int64_t r = (int16_t)u; x = {(double)r, r, false, false}; return true; }
                    if (op == 205u) { int64_t r = (uint16_t)u; x = {(double)r, r, false, false}; return true; }
                    if (op == 206u) { int64_t r = (int32_t)u; x = {(double)r, r, false, false}; return true; }
                    if (op == 207u) { uint64_t r = (uint32_t)u; x = {(double)r, (int64_t)r, false, true}; return true; }
                    if (op == 208u) { int64_t r = (int64_t)u; x = {(double)r, r, false, false}; return true; }
                    if (op == 209u) { x = {(double)u, (int64_t)u, false, true}; return true; }
                    return false;
                }
                double dv = x.d;
                if (dv != dv) return false;
                if (op == 202u) { if (dv <= -129.0 || dv >= 128.0) return false; int64_t r = (int8_t)(int64_t)dv; x = {(double)r, r, false, false}; return true; }
                if (op == 203u) { if (dv <= -1.0 || dv >= 256.0) return false; int64_t r = (uint8_t)(uint64_t)(dv < 0.0 ? 0.0 : dv); x = {(double)r, r, false, false}; return true; }
                if (op == 204u) { if (dv <= -32769.0 || dv >= 32768.0) return false; int64_t r = (int16_t)(int64_t)dv; x = {(double)r, r, false, false}; return true; }
                if (op == 205u) { if (dv <= -1.0 || dv >= 65536.0) return false; int64_t r = (uint16_t)(uint64_t)(dv < 0.0 ? 0.0 : dv); x = {(double)r, r, false, false}; return true; }
                if (op == 206u) { if (dv <= -2147483649.0 || dv >= 2147483648.0) return false; int64_t r = (int32_t)(int64_t)dv; x = {(double)r, r, false, false}; return true; }
                if (op == 207u) { if (dv <= -1.0 || dv >= 4294967296.0) return false; uint64_t r = (uint32_t)(uint64_t)(dv < 0.0 ? 0.0 : dv); x = {(double)r, (int64_t)r, false, true}; return true; }
                if (op == 208u) { if (dv < -9223372036854775808.0 || dv >= 9223372036854775808.0) return false; int64_t r = (int64_t)dv; x = {(double)r, r, false, false}; return true; }
                if (op == 209u) { if (dv <= -1.0 || dv >= 18446744073709551616.0) return false; uint64_t r = (uint64_t)(dv < 0.0 ? 0.0 : dv); x = {(double)r, (int64_t)r, false, true}; return true; }
                return false;
            }
            if (vsp < 2) return false;
            FpVal r = vst[--vsp], l = vst[vsp - 1];
            if (!l.is_fp && !r.is_fp) {
                if (l.is_u || r.is_u) return false; // fail closed on unsigned integer wrap semantics
                int64_t a = l.iv, b = r.iv, res = 0;
                if (op == 1u) {
                    res = (int64_t)((uint64_t)a + (uint64_t)b);
                    if (((a ^ res) & (b ^ res)) < 0) return false;
                } else if (op == 2u) {
                    res = (int64_t)((uint64_t)a - (uint64_t)b);
                    if (((a ^ b) & (a ^ res)) < 0) return false;
                } else if (op == 3u) {
                    if (a == 0 || b == 0) res = 0;
                    else {
                        if ((a == INT64_MIN && b == -1) || (b == INT64_MIN && a == -1)) return false;
                        res = (int64_t)((uint64_t)a * (uint64_t)b);
                        if (res / b != a) return false;
                    }
                } else if (op == 4u) {
                    if (b == 0 || (a == INT64_MIN && b == -1)) return false;
                    res = a / b;
                } else return false;
                vst[vsp - 1] = {(double)res, res, false, false};
                return true;
            }
            double ld = to_double(l), rd = to_double(r), outv = 0.0;
            if (op == 1u) outv = ld + rd;
            else if (op == 2u) outv = ld - rd;
            else if (op == 3u) outv = ld * rd;
            else if (op == 4u) { if (rd == 0.0) return false; outv = ld / rd; }
            else return false;
            vst[vsp - 1] = {outv, 0, true, false};
            return true;
        };
        for (uint32_t p = s; p < e; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (expect_val) {
                if (k == TK_FLOAT) {
                    if (vsp >= 24) return false;
                    uint64_t bits = __ldg(cur.vals + p);
                    double dv; memcpy(&dv, &bits, 8);
                    if (__ldg(cur.ts->d_flags + p) & TF_FLOAT32) dv = (double)(float)dv;
                    vst[vsp++] = {dv, 0, true, false}; expect_val = false; saw_float = true;
                } else if (k == TK_INT) {
                    if (vsp >= 24) return false;
                    uint64_t uv = __ldg(cur.vals + p);
                    bool is_u = (__ldg(cur.ts->d_flags + p) & TF_UNSIGNED) != 0 || uv > (uint64_t)INT64_MAX;
                    vst[vsp++] = {(double)uv, (int64_t)uv, false, is_u}; expect_val = false;
                } else if (k == TK_CHAR) {
                    if (vsp >= 24) return false;
                    int64_t cv = (int64_t)__ldg(cur.vals + p);
                    vst[vsp++] = {(double)cv, cv, false, false}; expect_val = false;
                } else if (k == TK_IDENT) {
                    if (vsp >= 24) return false;
                    uint64_t nh = __ldg(cur.vals + p);
                    const char* ns = cur.src + __ldg(cur.offs + p);
                    uint32_t nl = __ldg(cur.lens + p);
                    int32_t li = find_local(nh, ns, nl);
                    if (li >= 0 && sc->locals[li].kind == 3) {
                        int64_t ev = sc->locals[li].enum_val;
                        vst[vsp++] = {(double)ev, ev, false, false}; expect_val = false;
                    } else if (li < 0) {
                        int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, nh, ns, nl);
                        if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) {
                            int64_t ev = env->syms[sid].val;
                            vst[vsp++] = {(double)ev, ev, false, false}; expect_val = false;
                        } else return false;
                    } else return false;
                } else if (k == TK_LPAREN) {
                    // Check simple scalar cast: `(float)`, `(double)`, `(char)`, `(short)`, `(int)`, `(long)`, etc.
                    uint32_t q = p + 1u;
                    bool is_u = false, is_s = false, is_c = false, is_sh = false, is_i = false, is_f = false, is_d = false;
                    int n_long = 0;
                    bool ok_cast = true;
                    while (q < e && __ldg(cur.kinds + q) != TK_RPAREN) {
                        uint8_t tk = __ldg(cur.kinds + q);
                        if (tk == TK_UNSIGNED) is_u = true;
                        else if (tk == TK_SIGNED) is_s = true;
                        else if (tk == TK_CHAR_KW) is_c = true;
                        else if (tk == TK_SHORT) is_sh = true;
                        else if (tk == TK_INT_KW) is_i = true;
                        else if (tk == TK_LONG) n_long++;
                        else if (tk == TK_FLOAT_KW) is_f = true;
                        else if (tk == TK_DOUBLE) is_d = true;
                        else { ok_cast = false; break; }
                        q++;
                    }
                    bool any_int = is_u || is_s || is_c || is_sh || is_i || n_long > 0;
                    if (ok_cast && q > p + 1u && q < e && __ldg(cur.kinds + q) == TK_RPAREN &&
                        ((is_f && !is_d && !any_int) ||
                         (is_d && !is_f && !any_int) ||
                         (any_int && !is_f && !is_d && !(is_u && is_s) && n_long <= 2 &&
                          ((int)is_c + (int)is_sh + (n_long > 0 ? 1 : 0) <= 1)))) {
                        if (osp >= 24) return false;
                        if (is_f) { ost[osp++] = 210u; saw_float = true; }
                        else if (is_d) { ost[osp++] = 211u; saw_float = true; }
                        else if (is_c) {
                            bool uc = is_u || (!is_s && (env->compile_flags & CF_UNSIGNED_CHAR));
                            ost[osp++] = uc ? 203u : 202u;
                        } else if (is_sh) ost[osp++] = is_u ? 205u : 204u;
                        else if (n_long > 0) ost[osp++] = is_u ? 209u : 208u;
                        else ost[osp++] = is_u ? 207u : 206u;
                        p = q; continue;
                    }
                    if (osp >= 24) return false;
                    ost[osp++] = 0u;
                } else if (k == TK_PLUS || k == TK_MINUS) {
                    if (osp >= 24) return false;
                    ost[osp++] = (k == TK_PLUS) ? 200u : 201u;
                } else return false;
            } else {
                if (k == TK_RPAREN) {
                    while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return false; }
                    if (osp == 0) return false;
                    osp--;
                } else {
                    uint8_t mop = (k == TK_PLUS) ? 1u : (k == TK_MINUS) ? 2u : (k == TK_STAR) ? 3u : (k == TK_SLASH) ? 4u : 0u;
                    if (mop == 0u) return false;
                    int pr = prec(mop);
                    while (osp > 0 && ost[osp - 1] != 0u && prec(ost[osp - 1]) >= pr) {
                        if (!apply_top()) return false;
                    }
                    if (osp >= 24) return false;
                    ost[osp++] = mop; expect_val = true;
                }
            }
        }
        if (expect_val) return false;
        while (osp > 0) { if (ost[osp - 1] == 0u || !apply_top()) return false; }
        if (vsp != 1) return false;
        if (!vst[0].is_fp) {
            if (vst[0].is_u ? ((uint64_t)vst[0].iv > (1ULL << 53))
                            : (vst[0].iv < -(1LL << 53) || vst[0].iv > (1LL << 53)))
                return false;
        }
        out_d = to_double(vst[0]);
        if (out_saw_float) *out_saw_float = saw_float;
        return true;
    }

    __device__ __noinline__ uint32_t scan_expr_end(uint32_t start, bool stop_on_comma) const {
        uint32_t p = start;
        int pd = 0, bd = 0, sd = 0;
        const uint32_t* dm = cur.ts->d_match;
        while (p < cur.end) {
            uint8_t tk = __ldg(cur.kinds + p);
            if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
                if (dm) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < cur.end) { p = m + 1u; continue; }
                }
                if (tk == TK_LPAREN) pd++; else if (tk == TK_LBRACE) bd++; else sd++;
            } else if (tk == TK_RPAREN) {
                if (pd == 0 && bd == 0 && sd == 0) break;
                if (pd > 0) pd--;
            } else if (tk == TK_RBRACE) {
                if (pd == 0 && bd == 0 && sd == 0) break;
                if (bd > 0) bd--;
            } else if (tk == TK_RBRACK) {
                if (pd == 0 && bd == 0 && sd == 0) break;
                if (sd > 0) sd--;
            } else if (pd == 0 && bd == 0 && sd == 0) {
                if (tk == TK_SEMI || tk == TK_COLON || (stop_on_comma && tk == TK_COMMA)) break;
            }
            p++;
        }
        return p;
    }

    __device__ __noinline__ bool try_emit_const_fp_as_int(uint32_t s, uint32_t e, uint32_t dst_tid) {
        if (s >= e || dst_tid >= env->num_types) return false;
        const TypeRec& dt = env->types[dst_tid];
        if (!ty_is_int(dt) || dt.kind == TY_I128 || dt.kind == TY_U128) return false;
        double dv = 0.0;
        bool saw_float = false;
        if (!try_eval_fast_const_fp(s, e, dv, &saw_float) || !saw_float) return false;
        if (dv != dv) return false; // NaN
        uint64_t iv = 0;
        if (dt.kind == TY_BOOL) {
            iv = (dv != 0.0) ? 1ULL : 0ULL;
        } else if (dt.is_unsigned) {
            if (dv < 0.0 || dv >= 18446744073709551616.0) return false;
            iv = (uint64_t)dv;
            if (dt.size == 1) iv = (uint8_t)iv;
            else if (dt.size == 2) iv = (uint16_t)iv;
            else if (dt.size == 4) iv = (uint32_t)iv;
        } else {
            if (dv < -9223372036854775808.0 || dv >= 9223372036854775808.0) return false;
            int64_t sv = (int64_t)dv;
            if (dt.size == 1) sv = (int8_t)sv;
            else if (dt.size == 2) sv = (int16_t)sv;
            else if (dt.size == 4) sv = (int32_t)sv;
            iv = (uint64_t)sv;
        }
        a.mov_ri64(RAX, iv);
        return true;
    }

    __device__ __noinline__ bool try_emit_static_int_array_fast(uint32_t doff, uint32_t decl_tid) {
        const uint32_t* dm = cur.ts->d_match;
        if (!dm || cur.kind() != TK_LBRACE) return false;
        const TypeRec& at = env->types[decl_tid];
        if (at.kind != TY_ARRAY) return false;
        const TypeRec& et = env->types[at.base];
        bool is_fp = (et.kind == TY_F32 || et.kind == TY_F64);
        if (!is_fp && (!ty_is_int(et) || (et.size != 1 && et.size != 2 && et.size != 4 && et.size != 8))) return false;
        uint32_t rb = __ldg(dm + cur.pos);
        if (rb == UINT32_MAX || rb >= cur.end || (rb - cur.pos) < 64u) return false;
        uint32_t esz = et.size;
        uint32_t arr_len = at.array_len;
        bool is_bool = (et.kind == TY_BOOL);
        uint32_t p = cur.pos + 1u;
        uint32_t cur_idx = 0u;
        while (p < rb) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LBRACK) {
                uint32_t rbr = __ldg(dm + p);
                if (rbr == UINT32_MAX || rbr >= rb || rbr <= p + 1u) return false;
                int64_t iv = 0;
                if (try_eval_fast_const(p + 1u, rbr, iv) != 1 || iv < 0 || iv > 65536LL) return false;
                cur_idx = (uint32_t)iv;
                p = rbr + 1u;
                if (p < rb && __ldg(cur.kinds + p) == TK_ASSIGN) p++;
            } else if (k == TK_DOT || k == TK_LBRACE) {
                return false;
            }
            if (p >= rb) break;
            uint32_t val_s = p;
            int pd = 0, bd = 0, sd = 0;
            while (p < rb) {
                uint8_t vk = __ldg(cur.kinds + p);
                if (vk == TK_LPAREN || vk == TK_LBRACE || vk == TK_LBRACK) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < rb) { p = m + 1u; continue; }
                    if (vk == TK_LPAREN) pd++; else if (vk == TK_LBRACE) bd++; else sd++;
                } else if (vk == TK_RPAREN) pd--;
                else if (vk == TK_RBRACE) bd--;
                else if (vk == TK_RBRACK) sd--;
                else if (vk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) break;
                p++;
            }
            uint32_t val_e = p;
            uint64_t uv = 0;
            if (is_fp) {
                double dv = 0.0;
                if (!try_eval_fast_const_fp(val_s, val_e, dv)) return false;
                if (et.kind == TY_F32) { float fv = (float)dv; uint32_t fb; memcpy(&fb, &fv, 4); uv = fb; }
                else memcpy(&uv, &dv, 8);
            } else {
                int64_t ev = 0;
                // Iterative short-circuit ternary `cond ? a : b` evaluator using fast Shunting-Yard!
                uint32_t es = val_s, ee = val_e;
                bool fast_ok = false;
                for (int t_iter = 0; t_iter < 32 && es < ee; t_iter++) {
                    // Peel outer balanced parentheses
                    while (es + 1u < ee && __ldg(cur.kinds + es) == TK_LPAREN && __ldg(dm + es) == ee - 1u) {
                        es++; ee--;
                    }
                    // Scan for top-level '?' using O(1) d_match jumps!
                    uint32_t qpos = UINT32_MAX;
                    for (uint32_t q = es; q < ee; ) {
                        uint8_t qk = __ldg(cur.kinds + q);
                        if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                            uint32_t m = __ldg(dm + q);
                            if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                            qpos = UINT32_MAX; break;
                        }
                        if (qk == TK_QUEST) { qpos = q; break; }
                        q++;
                    }
                    if (qpos == UINT32_MAX) {
                        if (try_eval_fast_const(es, ee, ev) == 1) fast_ok = true;
                        break;
                    }
                    // Find matching ':' at ternary depth 0
                    uint32_t colpos = UINT32_MAX;
                    int qd = 0;
                    for (uint32_t q = qpos + 1u; q < ee; ) {
                        uint8_t qk = __ldg(cur.kinds + q);
                        if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                            uint32_t m = __ldg(dm + q);
                            if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                            break;
                        }
                        if (qk == TK_QUEST) qd++;
                        else if (qk == TK_COLON) {
                            if (qd == 0) { colpos = q; break; }
                            qd--;
                        }
                        q++;
                    }
                    if (colpos == UINT32_MAX) break;
                    int64_t cv = 0;
                    if (try_eval_fast_const(es, qpos, cv) != 1) break;
                    if (cv != 0) { es = qpos + 1u; ee = colpos; }
                    else         { es = colpos + 1u; }
                }
                if (!fast_ok && !is_range_pure_const(val_s, val_e, ev)) {
                    double dv = 0.0;
                    if (!try_eval_fast_const_fp(val_s, val_e, dv)) return false;
                    ev = (int64_t)dv;
                }
                if (is_bool) ev = (ev != 0) ? 1 : 0;
                uv = (uint64_t)ev;
            }
            if (cur_idx < arr_len && doff + (cur_idx + 1u) * esz <= env->data_cap) {
                uint8_t* dst = env->data + doff + cur_idx * esz;
                for (uint32_t b = 0; b < esz; b++) dst[b] = (uint8_t)((uv >> (b * 8u)) & 0xFFu);
            }
            cur_idx++;
            if (p < rb && __ldg(cur.kinds + p) == TK_COMMA) p++;
        }
        cur.pos = rb + 1u;
        return true;
    }

    // Inspect original tokens even if constant propagation eliminated
    // the read. Only diagnose when we can see the entire remaining
    // scope. A conservative token limit bounds work on generated files.
    __device__ __noinline__ void check_local_use(uint64_t hash, unsigned start, bool parameter) {
        if (inline_depth || start>=cur.end || !hash) return;
        bool assigned=false;
        unsigned braces=0;
        for (unsigned i=start; i<cur.end && i-start<2048; ++i) {
            unsigned k=cur.kinds[i];
            if (k==TK_LBRACE) ++braces;
            if (k==TK_RBRACE) {
                if (braces) { --braces; continue; }
                uint64_t bit=parameter ? (assigned ? AW_SET_PARAM : AW_UNUSED_PARAM)
                                       : (assigned ? AW_UNUSED_SET : AW_UNUSED_VARIABLE);
                warnings |= env->warnings.enabled & bit;
                return;
            }
            if (k!=TK_IDENT || cur.vals[i]!=hash) continue;
            if (i && (cur.kinds[i-1]==TK_DOT || cur.kinds[i-1]==TK_ARROW)) continue;
            if (i+1<cur.end && cur.kinds[i+1]==TK_ASSIGN) {
                assigned=true;
                continue;
            }
            return;
        }
    }

    // A single unbraced assignment guarded by if can leave a scalar
    // uninitialized. Only diagnose an immediately following direct read.
    __device__ void check_conditional_init(uint64_t hash, unsigned pos) {
        if (!cur.ts->d_match || pos+2>=cur.end || cur.kinds[pos]!=TK_IF ||
            cur.kinds[pos+1]!=TK_LPAREN) return;
        unsigned rp=cur.ts->d_match[pos+1];
        if (rp<=pos+1 || rp>=cur.end || cur.end-rp<7 || cur.kinds[rp+1]!=TK_IDENT ||
            cur.vals[rp+1]!=hash || cur.kinds[rp+2]!=TK_ASSIGN) return;
        if (rp==pos+3 && cur.kinds[pos+2]==TK_INT && cur.vals[pos+2]) return;
        unsigned i=rp+3;
        while (i<cur.end && i-rp<128 && cur.kinds[i]!=TK_SEMI) ++i;
        if (i+3<cur.end && cur.kinds[i]==TK_SEMI && cur.kinds[i+1]==TK_RETURN &&
            cur.kinds[i+2]==TK_IDENT && cur.vals[i+2]==hash && cur.kinds[i+3]==TK_SEMI)
            warnings |= AW_MAYBE_UNINIT;
    }

    // Match nonnull attributes on this definition and direct null tests
    // of the named pointer. Attribute argument numbering starts at one.
    __device__ __noinline__ void check_nonnull(uint64_t hash, unsigned index) {
        unsigned start=cur.pos;
        while (start && cur.pos-start<256 && cur.kinds[start-1]!=TK_SEMI &&
               cur.kinds[start-1]!=TK_RBRACE) --start;
        bool marked=false;
        for (unsigned i=start; i+3<cur.pos; ++i) {
            if (cur.kinds[i]!=TK_ATTRIBUTE || cur.kinds[i+1]!=TK_LPAREN ||
                cur.kinds[i+2]!=TK_LPAREN || cur.kinds[i+3]!=TK_IDENT) continue;
            if (cur.vals[i+3]!=decl_fnv1a_cstr("nonnull") &&
                cur.vals[i+3]!=decl_fnv1a_cstr("__nonnull__")) continue;
            unsigned j=i+4;
            if (j<cur.pos && cur.kinds[j]==TK_RPAREN) marked=true;
            if (j<cur.pos && cur.kinds[j]==TK_LPAREN) {
                for (++j; j<cur.pos && cur.kinds[j]!=TK_RPAREN; ++j)
                    if (cur.kinds[j]==TK_INT && cur.vals[j]==index) marked=true;
            }
        }
        if (!marked) return;
        for (unsigned i=cur.pos+1; i<cur.end && i-cur.pos<1024; ++i) {
            if (cur.kinds[i]!=TK_IDENT || cur.vals[i]!=hash || cur.kinds[i-1]==TK_DOT ||
                cur.kinds[i-1]==TK_ARROW) continue;
            if (cur.kinds[i-1]==TK_BANG || (i+2<cur.end &&
                (cur.kinds[i+1]==TK_EQ || cur.kinds[i+1]==TK_NE) &&
                cur.kinds[i+2]==TK_INT && !cur.vals[i+2])) warnings |= AW_NONNULL;
        }
    }

    __device__ static unsigned a64_xreg(const char* name, unsigned len) {
        if ((len!=2 && len!=3) || name[0]!='x' || name[1]<'0' || name[1]>'9') return UINT32_MAX;
        unsigned reg=name[1]-'0';
        if (len==2) return reg;
        if (!reg || name[2]<'0' || name[2]>'9') return UINT32_MAX;
        reg=10*reg+(name[2]-'0');
        return reg<=30 ? reg : UINT32_MAX;
    }

    __device__ __noinline__ void gen_local_decl(int depth) {
#ifdef GPUCC_ARCH_D_ONLY
        if (par_in_chunk && scope_depth <= par_root_scope_depth) {
            par_chunk_abort = true;
            return;
        }
#endif
        // GNU `__auto_type x [__attribute__((...))] = expr;` (Linux min()/max()/scoped_user_*!)
        if (cur.kind() == TK_AUTO_TYPE || (cur.kind() == TK_CONST && cur.kind(1) == TK_AUTO_TYPE)) {
            if (cur.kind() == TK_CONST) cur.pos++;
            warnings |= env->warnings.enabled & AW_GNU;
            cur.pos++; // consume __auto_type
            DeclAttrInfo dattr{}; uint16_t dflags = 0, dalign = 0;
            skip_gnu_attrs(cur, *env, dflags, dalign, &dattr.asm_off, &dattr.asm_len, &dattr);
            if (cur.kind() == TK_IDENT) {
                uint32_t nt = cur.pos++;
                skip_gnu_attrs(cur, *env, dflags, dalign, &dattr.asm_off, &dattr.asm_len, &dattr);
                cur.match(TK_ASSIGN);
                uint32_t is = cur.pos;
                ExprVal rhs = gen_assign(depth + 1);
                uint32_t ie = cur.pos;
                uint32_t decl_tid = ty_decay(*env, rhs.type_id);
                const TypeRec& vt = env->types[decl_tid];
                uint32_t al = (dalign > vt.align) ? dalign : (vt.align ? vt.align : 8);
                int32_t slot = alloc_stack(vt.size ? vt.size : 8, al);
                emit_store(decl_tid, RBP, slot);
                int64_t l_kval = 0; uint8_t l_kk = 0; int32_t l_ksym = -1;
                if (dattr.cleanup_len > 0) {
                    int32_t csid = tu_find_sym(*env, cur.src, env->sym_hash,
                                               dattr.cleanup_hash, cur.src + dattr.cleanup_off, dattr.cleanup_len);
                    if (csid >= 0) {
                        l_kk = 4;
                        l_ksym = csid;
                        env->syms[csid].is_referenced |= 1u;
                    }
                }
                if (l_kk == 0 && is < ie && !ty_is_agg(vt) && !ty_is_float(vt) && is_range_pure_const(is, ie, l_kval)) {
                    l_kk = 1;
                }
                add_local(cur.vals[nt], cur.offs[nt], cur.lens[nt], decl_tid, slot, 0, l_kval, l_kk, l_ksym);
            }
            cur.match(TK_SEMI);
            return;
        }
        // Fast-path: simple primitive scalar local decl `[const] (int|unsigned int|long|unsigned long|float|double|bool) name ( ; | = imm/local ; )`!
        // Skips parse_type_specifiers (75KB) + VLA scan + parse_declarator (98KB) + skip_gnu_attrs + gen_local_init (64KB)!
        {
            uint32_t fp = cur.pos;
            if (fp < cur.end && __ldg(cur.kinds + fp) == TK_CONST) fp++;
            uint32_t ftid = UINT32_MAX;
            if (fp < cur.end) {
                uint8_t fk0 = __ldg(cur.kinds + fp);
                if (fk0 == TK_INT_KW)        { ftid = TID_I32; fp++; }
                else if (fk0 == TK_LONG)     { ftid = TID_I64; fp++; }
                else if (fk0 == TK_FLOAT_KW) { ftid = TID_F32; fp++; }
                else if (fk0 == TK_DOUBLE)   { ftid = TID_F64; fp++; }
                else if (fk0 == TK_BOOL)     { ftid = TID_BOOL; fp++; }
                else if (fk0 == TK_UNSIGNED && fp + 1u < cur.end) {
                    uint8_t fk1 = __ldg(cur.kinds + fp + 1u);
                    if (fk1 == TK_INT_KW)   { ftid = TID_U32; fp += 2u; }
                    else if (fk1 == TK_LONG){ ftid = TID_U64; fp += 2u; }
                }
            }
            if (ftid != UINT32_MAX && fp + 1u < cur.end && __ldg(cur.kinds + fp) == TK_IDENT) {
                uint8_t fk_after = __ldg(cur.kinds + fp + 1u);
                if ((env->warnings.enabled & (AW_UNUSED_VARIABLE | AW_UNUSED_SET)) &&
                    (fk_after==TK_SEMI || fk_after==TK_ASSIGN))
                    check_local_use(cur.vals[fp], fp+1, false);
                if (fk_after == TK_SEMI) {
                    if (cur.kind()==TK_CONST) warnings |= env->warnings.enabled & AW_CONST_INIT;
                    if (env->warnings.enabled & AW_MAYBE_UNINIT)
                        check_conditional_init(cur.vals[fp],fp+2);
                    const TypeRec& vt = env->types[ftid];
                    int32_t slot = alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                    if (env->compile_flags & CF_AUTO_ZERO) emit_zero_stack(slot, vt.size);
                    add_local(__ldg(cur.vals + fp), __ldg(cur.offs + fp), __ldg(cur.lens + fp), ftid, slot, 0, 0, 0, -1);
                    cur.pos = fp + 2u;
                    return;
                }
                if (fk_after == TK_ASSIGN) {
                    if ((env->warnings.enabled & AW_INIT_SELF) && fp+3<cur.end &&
                        cur.kinds[fp+2]==TK_IDENT && cur.vals[fp+2]==cur.vals[fp] &&
                        cur.kinds[fp+3]==TK_SEMI) warnings |= AW_INIT_SELF;
                    uint32_t save_p = cur.pos;
                    cur.pos = fp + 2u;
                    uint32_t r_next = 0, r_tid = 0; int64_t r_iv = 0; int32_t r_slot = 0;
                    if (try_peek_imm_leaf(r_next, r_iv, r_tid) &&
                        r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI &&
                        (ftid != TID_BOOL || r_iv == 0 || r_iv == 1)) {
                        const TypeRec& vt = env->types[ftid];
                        int32_t slot = alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                        uint8_t l_kk = (!ty_is_float(vt)) ? 1u : 0u;
                        add_local(__ldg(cur.vals + fp), __ldg(cur.offs + fp), __ldg(cur.lens + fp), ftid, slot, 0, r_iv, l_kk, -1);
                        a.mov_ri64(RAX, (uint64_t)r_iv);
                        implicit_cast(r_tid, ftid);
                        emit_store(ftid, RBP, slot);
                        cur.pos = r_next + 1u;
                        return;
                    }
                    if (!is_kernel_model() && try_peek_local_scalar_leaf(r_next, r_slot, r_tid) &&
                        r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI) {
                        const TypeRec& vt = env->types[ftid];
                        int32_t slot = alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                        add_local(__ldg(cur.vals + fp), __ldg(cur.offs + fp), __ldg(cur.lens + fp), ftid, slot, 0, 0, 0, -1);
                        emit_load(r_tid, RBP, r_slot);
                        implicit_cast(r_tid, ftid);
                        emit_store(ftid, RBP, slot);
                        cur.pos = r_next + 1u;
                        return;
                    }
                    cur.pos = save_p;
                }
            }
        }
        uint16_t flags = 0, align_ov = 0;
        DeclAttrInfo base_attr{};
        LocalTypedefTable lt = get_ltabs();
        uint32_t base_tid = parse_type_specifiers(cur, *env, flags, align_ov, 0, &lt, &base_attr);
        if ((env->compile_flags & CF_AARCH64) && (flags & SF_THREAD)) err_code=-102;
        if (cur.match(TK_SEMI)) return;

        while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_EOF) {
            // Check for C99 VLA `Type name[runtime_expr]`!
            uint32_t name_tok = UINT32_MAX;
            // Quick check for simple VLA: `IDENT [ non_const_expr ]`
            bool is_vla = false;
            uint32_t decl_tid = base_tid;
            if (cur.kind() == TK_IDENT && cur.kind(1) == TK_LBRACK && cur.kind(2) != TK_RBRACK) {
                // Probe if bracket contains non-constant runtime expression (contains a local var)
                uint32_t p = cur.pos + 2;
                int bd = 1;
                while (p < cur.end && bd > 0) {
                    uint8_t pk = cur.ts->d_kind[p];
                    if (pk == TK_LBRACK) bd++;
                    else if (pk == TK_RBRACK) { bd--; if (bd == 0) break; }
                    else if (pk == TK_SIZEOF || pk == TK_ALIGNOF || pk == TK_BUILTIN_OFFSETOF || pk == TK_TYPEOF) {
                        // sizeof(local_var) / alignof / offsetof / typeof are compile-time constants, NOT VLAs!
                        p++;
                        if (p < cur.end && cur.ts->d_kind[p] == TK_LPAREN) {
                            int pd = 1; p++;
                            while (p < cur.end && pd > 0) {
                                uint8_t qk = cur.ts->d_kind[p];
                                if (qk == TK_LPAREN) pd++;
                                else if (qk == TK_RPAREN) pd--;
                                p++;
                            }
                            continue;
                        } else if (p < cur.end && cur.ts->d_kind[p] == TK_IDENT) {
                            p++;
                            continue;
                        }
                        continue;
                    }
                    else if (pk == TK_IDENT) {
                        int32_t li = find_local(cur.ts->d_val[p], cur.ts->d_src + cur.ts->d_off[p], cur.ts->d_len[p]);
                        if (li >= 0 && sc->locals[li].kind != 2 && sc->locals[li].kind != 3) is_vla = true;
                        else {
                            int32_t gs = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, cur.ts->d_val[p], cur.ts->d_src + cur.ts->d_off[p], cur.ts->d_len[p]);
                            if (gs >= 0 && env->syms[gs].kind == SYM_VAR) is_vla = true;
                        }
                    }
                    p++;
                }
            }

            if (is_vla) {
                needs_guard = true;
                if (env->compile_flags & CF_ERR_VLA) err_code = -107;
                else warnings |= env->warnings.enabled & AW_VLA;
                name_tok = cur.pos++;
                cur.match(TK_LBRACK);
                gen_expr(depth + 1); // count in RAX
                cur.match(TK_RBRACK);
                uint32_t esz = env->types[base_tid].size ? env->types[base_tid].size : 1;
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.add_ri64(RAX, 15);
                a.and_ri64(RAX, -16);
                a.sub_rr64(RSP, RAX);
                int32_t ptr_slot = alloc_stack(8, 8);
                a.mov_mr64(RBP, ptr_slot, RSP);
                if (env->compile_flags & CF_AUTO_ZERO) {
                    // The rounded allocation size is still in RAX. Initialize
                    // on every entry into the scope, including loop iterations.
                    a.mov_rr64(RCX, RAX);
                    a.mov_rr64(RDI, RSP);
                    a.xor_rr32(RAX, RAX);
                    a.rep_stosb();
                }
                add_local(cur.ts->d_val[name_tok], cur.ts->d_off[name_tok], cur.ts->d_len[name_tok],
                          tu_make_ptr(*env, base_tid), ptr_slot, 4);
                if (!cur.match(TK_COMMA)) break;
                continue;
            }

            decl_tid = parse_declarator(cur, *env, base_tid, name_tok, false, 0, &lt);
            DeclAttrInfo dattr = base_attr;
            uint16_t dflags = flags, dalign = align_ov;
            skip_gnu_attrs(cur, *env, dflags, dalign, &dattr.asm_off, &dattr.asm_len, &dattr);

            if (name_tok != UINT32_MAX) {
                uint64_t nh = cur.ts->d_val[name_tok];
                uint32_t no = cur.ts->d_off[name_tok];
                uint32_t nl = cur.ts->d_len[name_tok];

                if ((env->warnings.enabled & AW_WRITE_STRINGS) && !(flags & SF_CONST) &&
                    env->types[decl_tid].kind==TY_PTR && env->types[base_tid].size==1 &&
                    cur.kind()==TK_ASSIGN && cur.kind(1)==TK_STR)
                    warnings |= AW_WRITE_STRINGS;
                if (flags & SF_TYPEDEF) {
                    add_local(nh, no, nl, decl_tid, 0, 2);
                    if (num_ltypedefs < 128) {
                        sc->ltypedefs[num_ltypedefs++] = {nh, tag_cur_off(no), nl, decl_tid};
                    }
                } else if (flags & SF_EXTERN || env->types[decl_tid].kind == TY_FUNC) {
                    // Extern local declaration -> ensure global sym exists
                    int32_t sid = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, nh, cur.ts->d_src + no, nl);
#ifdef GPUCC_ARCH_D_ONLY
                    if (env->parse_canon_mode && !env->single_threaded &&
                        env->types[decl_tid].kind == TY_FUNC &&
                        nl >= 21u && dev_streq_cstr(cur.ts->d_src + no, 21u, "__compiletime_assert_")) {
                        if (sid >= 0) {
                            add_local(nh, no, nl, decl_tid, sid, 5);
                        } else {
                            uint32_t seq = static_seq++;
                            SymRec sr{};
                            sr.name_hash = nh; sr.name_off = tag_cur_off(no); sr.name_len = nl;
                            sr.type_id = decl_tid;
                            sr.kind = SYM_FUNC; sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
                            sr.body_start = parse_jid;
                            sr.body_end = ((parse_gen & 3u) << 30) |
                                          ((parse_chunk_order & 0x3Fu) << 24) |
                                          (seq & 0x00FFFFFFu);
                            uint32_t sym_idx = atomicAdd(&env->num_syms, 1u);
                            if (sym_idx < env->max_syms) {
                                env->syms[sym_idx] = sr;
                                add_local(nh, no, nl, decl_tid, (int32_t)sym_idx, 5);
                            } else {
                                atomicExch(&env->storage_exhausted, 1u);
                            }
                        }
                    } else
#endif
                    if (sid < 0) {
                        SymRec sr{};
                        sr.name_hash = nh; sr.name_off = tag_cur_off(no); sr.name_len = nl;
                        sr.type_id = decl_tid;
                        sr.kind = (env->types[decl_tid].kind == TY_FUNC) ? SYM_FUNC : SYM_VAR;
                        sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
                        tu_add_sym(*env, env->sym_hash, sr);
                    }
                } else if (flags & SF_STATIC) {
                    // Static local variable -> emit into TU .data / .bss with unique synthetic name!
                    bool has_init = cur.match(TK_ASSIGN);
                    if (has_init && env->types[decl_tid].kind == TY_ARRAY && !env->types[decl_tid].is_complete) {
                        uint32_t cnt = 0;
                        const TypeRec& bt = env->types[env->types[decl_tid].base];
                        if ((!ty_is_int(bt) && !ty_is_float(bt)) || !try_count_static_int_array_fast(cnt)) {
                            cnt = count_init_array_len(cur, *env);
                        }
                        decl_tid = tu_make_array(*env, env->types[decl_tid].base, cnt, true);
                    }
                    const TypeRec& vt = env->types[decl_tid];
                    uint32_t al = (align_ov > vt.align) ? align_ov : (vt.align ? vt.align : 1);
                    uint32_t sz = vt.size ? vt.size : 8;
                    if (has_init && vt.kind == TY_STRUCT) sz += struct_flex_extra_bytes(cur, *env, decl_tid);

                    // Create unique synthetic name "L$<func_sym>$<seq>" in env->synth_names
                    uint32_t seq = static_seq++;
                    char nbuf[64];
                    int npos = 0;
                    nbuf[npos++] = '.'; nbuf[npos++] = 'L'; nbuf[npos++] = 's';
                    uint32_t v1 = func_sym_id, v2 = seq;
                    char tmp[16]; int k = 0;
                    do { tmp[k++] = '0' + (v1 % 10); v1 /= 10; } while (v1);
                    while (k--) nbuf[npos++] = tmp[k];
                    nbuf[npos++] = '_'; k = 0;
                    do { tmp[k++] = '0' + (v2 % 10); v2 /= 10; } while (v2);
                    while (k--) nbuf[npos++] = tmp[k];

                    uint32_t soff = atomicAdd(&env->synth_used, (uint32_t)npos + 1);
                    if (soff + npos < env->synth_cap) {
                        for (int c = 0; c < npos; c++) env->synth_names[soff + c] = nbuf[c];
                        env->synth_names[soff + npos] = '\0';
                    }

                    SymRec sr{};
                    sr.name_hash = fnv1a_hash(nbuf, (uint32_t)npos);
                    sr.name_off  = soff | 0x80000000u; // flag: lives in env->synth_names!
                    sr.name_len  = (uint32_t)npos;
                    sr.type_id   = decl_tid;
                    sr.kind      = SYM_VAR;
                    sr.linkage   = LINK_STATIC;
                    sr.is_defined = 1;
                    sr.object_align = al;
                    sr.explicit_align = dalign != 0;
                    sr.explicit_section = dattr.sec_len != 0;
                    sr.read_only = (dflags & SF_CONST) && vt.kind != TY_PTR;
#ifdef GPUCC_ARCH_D_ONLY
                    if (env->parse_canon_mode && !env->single_threaded) {
                        sr.body_start = parse_jid;
                        sr.body_end = ((parse_gen & 3u) << 30) |
                                      ((parse_chunk_order & 0x3Fu) << 24) |
                                      (seq & 0x00FFFFFFu);
                    }
#endif

                    if (has_init) {
                        uint32_t sec_off_t = tag_cur_off(dattr.sec_off);
                        uint16_t ssec = (dattr.sec_len > 0)
                            ? tu_get_or_add_custom_sec(*env, cur.src, sec_off_t, dattr.sec_len, false, (dflags & SF_CONST) != 0, false, al)
                            : SEC_DATA;
                        if (ssec == SEC_RODATA) {
                            // Initialized static bytes live in env->data; let AArch64 lowering place read-only objects in .rodata.
                            ssec = SEC_DATA;
                            sr.read_only = 1;
                        }
                        uint32_t doff = tu_alloc_data(*env, sz, al);
                        for (uint32_t z = 0; z < sz && doff + z < env->data_cap; z++) env->data[doff + z] = 0;
                        // Register symbol & local BEFORE emit_global_init so self-referential initializers
                        // (e.g. `LIST_HEAD_INIT(fn##_na.list)` in `register_nmi_handler`) resolve to `sym_idx`!
                        sr.section = ssec;
                        sr.val = (int64_t)doff;
                        uint32_t sym_idx = atomicAdd(&env->num_syms, 1u);
                        if (sym_idx < env->max_syms) env->syms[sym_idx] = sr;
                        if (ssec >= SEC_FIRST_CUSTOM && env->cdata_items) {
                            uint32_t ci = atomicAdd(&env->num_cdata_items, 1u);
                            if (ci < env->max_cdata_items) env->cdata_items[ci] = {sym_idx, doff, sz, al, 0, (uint16_t)(ssec - SEC_FIRST_CUSTOM), {0,0}};
                        }
                        add_local(nh, no, nl, decl_tid, (int32_t)sym_idx, 1);
                        bool deferred_init = false;
#ifdef GPUCC_ARCH_D_ONLY
                        if (d_def_static && d_def_static_cnt && num_ltypedefs == 0 && cur.ts->d_match &&
                            cur.kind() == TK_LBRACE && env->types[decl_tid].kind == TY_ARRAY) {
                            const TypeRec& dat = env->types[decl_tid];
                            const TypeRec& det = env->types[dat.base];
                            bool d_fp = (det.kind == TY_F32 || det.kind == TY_F64);
                            uint32_t drb = __ldg(cur.ts->d_match + cur.pos);
                            if ((d_fp || (ty_is_int(det) && (det.size == 1 || det.size == 2 || det.size == 4 || det.size == 8))) &&
                                drb != UINT32_MAX && drb < cur.end && (drb - cur.pos) >= 8192u) {
                                uint32_t di = atomicAdd(d_def_static_cnt, 1u);
                                if (di < DEF_STATIC_CAP) {
                                    uint8_t is_pch_ts = (pch_ts && cur.ts == pch_ts) ? 1u : 0u;
                                    d_def_static[di] = { tu_id, doff, decl_tid, cur.pos, drb, dat.array_len, is_pch_ts, ssec, 0u };
                                    cur.pos = drb + 1u;
                                    deferred_init = true;
                                }
                            }
                        }
#endif
                        if (!deferred_init) {
                            uint32_t save_init_p = cur.pos;
                            if (!try_emit_static_int_array_fast(doff, decl_tid)) {
                                cur.pos = save_init_p;
                                for (uint32_t z = 0; z < sz && doff + z < env->data_cap; z++) env->data[doff + z] = 0;
                                LocalTypedefTable lt_g = get_ltabs();
                                emit_global_init(cur, *env, doff, decl_tid, 0, ssec, &lt_g);
                            }
                        }
                    } else {
                        uint32_t sec_off_t = tag_cur_off(dattr.sec_off);
                        uint16_t ssec = (dattr.sec_len > 0)
                            ? tu_get_or_add_custom_sec(*env, cur.src, sec_off_t, dattr.sec_len, false, (dflags & SF_CONST) != 0, true, al)
                            : SEC_BSS;
                        sr.section = ssec;
                        if (ssec >= SEC_FIRST_CUSTOM) sr.val = 0LL;
                        else if (ssec == SEC_DATA) sr.val = (int64_t)tu_alloc_data(*env, sz, al);
                        else if (ssec == SEC_RODATA) sr.val = (int64_t)tu_alloc_rodata(*env, sz, al);
                        else sr.val = (int64_t)tu_alloc_bss(*env, sz, al);
                        uint32_t sym_idx = atomicAdd(&env->num_syms, 1u);
                        if (sym_idx < env->max_syms) env->syms[sym_idx] = sr;
                        if (ssec >= SEC_FIRST_CUSTOM && env->cdata_items) {
                            uint32_t ci = atomicAdd(&env->num_cdata_items, 1u);
                            if (ci < env->max_cdata_items) env->cdata_items[ci] = {sym_idx, UINT32_MAX, sz, al, 0, (uint16_t)(ssec - SEC_FIRST_CUSTOM), {0,0}};
                        }
                        add_local(nh, no, nl, decl_tid, (int32_t)sym_idx, 1);
                    }
                } else {
                    // Normal stack local variable
                    bool has_init = cur.match(TK_ASSIGN);
                    if (has_init && env->types[decl_tid].kind == TY_ARRAY && !env->types[decl_tid].is_complete) {
                        uint32_t cnt = count_init_array_len(cur, *env);
                        decl_tid = tu_make_array(*env, env->types[decl_tid].base, cnt, true);
                    }
                    const TypeRec& vt = env->types[decl_tid];
                    uint32_t al = (dalign > vt.align) ? dalign : (vt.align ? vt.align : 8);
                    if (vt.kind == TY_ARRAY || ty_is_agg(vt)) needs_guard = true;
                    int32_t slot = alloc_stack(vt.size ? vt.size : 8, al);
                    if (dflags & SF_VOLATILE) {
                        // Mark volatile slot as address-taken so GPU RegAlloc NEVER promotes it!
                        a.lea(R11, RBP, slot, vt.size ? vt.size : 8);
                    }
                    uint8_t l_kk = 0;
                    int32_t l_ksym = -1;
                    int64_t l_kval = 0;
                    // Local explicit register variable: `register unsigned long __val_gu asm("%rdx");` (get_user/put_user!)
                    if ((dflags & SF_REGISTER) && dattr.asm_len > 0) {
                        const char* rn = tu_str_ptr(*env, cur.src, tag_cur_off(dattr.asm_off));
                        uint32_t rl = dattr.asm_len;
                        if (rl > 0 && rn[0] == '%') { rn++; rl--; }
                        int8_t rr = -1;
                        if (dev_streq_cstr(rn, rl, "rax") || dev_streq_cstr(rn, rl, "eax") || dev_streq_cstr(rn, rl, "ax") || dev_streq_cstr(rn, rl, "al")) rr = RAX;
                        else if (dev_streq_cstr(rn, rl, "rcx") || dev_streq_cstr(rn, rl, "ecx") || dev_streq_cstr(rn, rl, "cx") || dev_streq_cstr(rn, rl, "cl")) rr = RCX;
                        else if (dev_streq_cstr(rn, rl, "rdx") || dev_streq_cstr(rn, rl, "edx") || dev_streq_cstr(rn, rl, "dx") || dev_streq_cstr(rn, rl, "dl")) rr = RDX;
                        else if (dev_streq_cstr(rn, rl, "rbx") || dev_streq_cstr(rn, rl, "ebx") || dev_streq_cstr(rn, rl, "bx") || dev_streq_cstr(rn, rl, "bl")) rr = RBX;
                        else if (dev_streq_cstr(rn, rl, "rsi") || dev_streq_cstr(rn, rl, "esi") || dev_streq_cstr(rn, rl, "si")) rr = RSI;
                        else if (dev_streq_cstr(rn, rl, "rdi") || dev_streq_cstr(rn, rl, "edi") || dev_streq_cstr(rn, rl, "di")) rr = RDI;
                        else if (dev_streq_cstr(rn, rl, "rsp") || dev_streq_cstr(rn, rl, "esp")) rr = RSP;
                        else if (dev_streq_cstr(rn, rl, "rbp") || dev_streq_cstr(rn, rl, "ebp")) rr = RBP;
                        else if (dev_streq_cstr(rn, rl, "r8")  || dev_streq_cstr(rn, rl, "r8d"))  rr = R8;
                        else if (dev_streq_cstr(rn, rl, "r9")  || dev_streq_cstr(rn, rl, "r9d"))  rr = R9;
                        else if (dev_streq_cstr(rn, rl, "r10") || dev_streq_cstr(rn, rl, "r10d")) rr = R10;
                        else if (dev_streq_cstr(rn, rl, "r11") || dev_streq_cstr(rn, rl, "r11d")) rr = R11;
                        else if (dev_streq_cstr(rn, rl, "r12") || dev_streq_cstr(rn, rl, "r12d")) rr = R12;
                        else if (dev_streq_cstr(rn, rl, "r13") || dev_streq_cstr(rn, rl, "r13d")) rr = R13;
                        else if (dev_streq_cstr(rn, rl, "r14") || dev_streq_cstr(rn, rl, "r14d")) rr = R14;
                        else if (dev_streq_cstr(rn, rl, "r15") || dev_streq_cstr(rn, rl, "r15d")) rr = R15;
                        // AArch64 register variables constrain operands at
                        // the asm boundary. Keep their values in stack slots.
                        if (env->compile_flags & CF_AARCH64) {
                            unsigned reg = a64_xreg(rn,rl);
                            if (reg == UINT32_MAX) {
                                if (rl == 2 && rn[0] == 'r' && rn[1] >= '0' && rn[1] <= '7')
                                    reg = (unsigned)(rn[1] - '0');
                                else if (dev_streq_cstr(rn, rl, "lr"))
                                    reg = 30u;
                            }
                            if (reg<=8 || (reg>=19 && reg<=23) || reg==30u) {
                                l_kk = 5;
                                l_ksym = reg;
                            }
                        } else if (rr >= 0) { l_kk = 3; l_ksym = (int32_t)rr; }
                    }
                    // GNU `__attribute__((cleanup(fn)))` (Linux 6.12 `guard()` / `scoped_guard()` / `CLASS()`!)
                    if (l_kk == 0 && dattr.cleanup_len > 0) {
                        int32_t csid = tu_find_sym(*env, cur.src, env->sym_hash,
                                                   dattr.cleanup_hash, cur.src + dattr.cleanup_off, dattr.cleanup_len);
                        if (csid >= 0) {
                            l_kk = 4;
                            l_ksym = csid;
                            env->syms[csid].is_referenced |= 1u;
                        }
                    }
                    if (l_kk == 0 && has_init && !ty_is_agg(vt) && vt.kind != TY_ARRAY && cur.kind() != TK_LBRACE) {
                        if (!is_kernel_model() && !(env->compile_flags & CF_AARCH64)) {
                            uint8_t ik0 = cur.kind();
                            uint8_t ik1 = cur.kind(1);
                            if ((ik0 == TK_INT || ik0 == TK_CHAR) && (ik1 == TK_SEMI || ik1 == TK_COMMA) &&
                                !ty_is_float(vt) && !(dflags & SF_VOLATILE)) {
                                l_kk = 1; l_kval = (int64_t)cur.tok_val();
                            }
                        } else {
                        uint32_t is = cur.pos, ie = cur.pos;
                        int pd = 0, bd = 0;
                        while (ie < cur.end) {
                            uint8_t tk = cur.kinds[ie];
                            if (tk == TK_LPAREN) pd++;
                            else if (tk == TK_RPAREN) { if (pd > 0) pd--; else break; }
                            else if (tk == TK_LBRACE) bd++;
                            else if (tk == TK_RBRACE) { if (bd > 0) bd--; else break; }
                            else if ((tk == TK_COMMA || tk == TK_SEMI) && pd == 0 && bd == 0) break;
                            ie++;
                        }
                        uint32_t gsid = 0; int64_t gadd = 0;
                        int64_t cval = 0;
                        if (!ty_is_float(vt) && !(dflags & SF_VOLATILE) &&
                            ((env->compile_flags & CF_AARCH64) && vt.kind != TY_BOOL
                                 ? is_range_pure_const(is, ie, cval)
                                 : (if_cond_maybe_const(is, ie) && is_range_const_bool(is, ie, cval)))) {
                            l_kk = 1; l_kval = cval;
                        } else if ((vt.kind == TY_I8 || vt.kind == TY_I16 || vt.kind == TY_I32 || vt.kind == TY_I64) && !(dflags & SF_VOLATILE) &&
                                   is < ie && cur.kinds[is] == TK_BUILTIN_OBJ_SIZE &&
                                   (!(env->compile_flags & CF_AARCH64) || cur.lens[is] == sizeof("__builtin_object_size")-1) && is + 1 < ie && cur.kinds[is + 1] == TK_LPAREN) {
                            // `int sz = __builtin_object_size(addr, type)`: fold unknown size to -1 (type 0/1) or 0 (type 2/3)
                            // for signed integer locals (e.g. Linux `check_copy_size` eliminating `__bad_copy_from`/`__bad_copy_to`).
                            TokCursor oc{cur.ts, is + 2, ie, cur.dscr};
                            int d = 0;
                            while (oc.pos < oc.end) {
                                uint8_t tk = oc.kind();
                                if (tk == TK_LPAREN) d++;
                                else if (tk == TK_RPAREN) { if (d == 0) break; d--; }
                                else if (tk == TK_COMMA && d == 0) break;
                                oc.pos++;
                            }
                            int64_t os_type = 0;
                            if (oc.match(TK_COMMA)) os_type = parse_const_expr(oc, *env, 0);
                            l_kk = 1;
                            l_kval = (os_type & 2) ? 0LL : -1LL;
                        } else if (!(dflags & SF_VOLATILE) &&
                                   (!(env->compile_flags & CF_AARCH64) || vt.kind == TY_PTR) &&
                                   try_extract_global_sym_expr(is, ie, false, gsid, gadd)) {
                            l_kk = 2; l_ksym = (int32_t)gsid; l_kval = gadd;
                        }
                        }
                    }
                    add_local(nh, no, nl, decl_tid, slot, 0, l_kval, l_kk, l_ksym);
                    if (has_init) {
                        bool fast_init_done = false;
                        if (!ty_is_agg(vt) && vt.kind != TY_ARRAY && cur.kind() != TK_LBRACE) {
                            uint32_t r_next = 0, r_tid = 0; int64_t r_iv = 0; int32_t r_slot = 0;
                            if (try_peek_imm_leaf(r_next, r_iv, r_tid)) {
                                uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA) {
                                    a.mov_ri64(RAX, (uint64_t)r_iv);
                                    implicit_cast(r_tid, decl_tid);
                                    emit_store(decl_tid, RBP, slot);
                                    cur.pos = r_next;
                                    fast_init_done = true;
                                }
                            } else if (try_peek_local_scalar_leaf(r_next, r_slot, r_tid)) {
                                uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA) {
                                    emit_load(r_tid, RBP, r_slot);
                                    implicit_cast(r_tid, decl_tid);
                                    emit_store(decl_tid, RBP, slot);
                                    cur.pos = r_next;
                                    fast_init_done = true;
                                }
                            }
                        }
                        if (!fast_init_done) gen_local_init(decl_tid, slot, false, depth + 1);
                    } else if (env->compile_flags & CF_AUTO_ZERO) {
                        emit_zero_stack(slot, vt.size);
                    }
                }
            }
            if (!cur.match(TK_COMMA)) break;
        }
        cur.match(TK_SEMI);
    }

#ifdef GPUCC_ARCH_D_ONLY
    template<class Decoder>
    __device__ __noinline__ bool gen_a64_exclusive(const char* text, unsigned len, int depth, Decoder& decode) {
        A64ExclusiveAsm loop{};
        loop.text=text;
        loop.len=len;
        unsigned count=0;
        for (unsigned group=0; group<2; ++group) {
            if (!cur.match(TK_COLON)) return false;
            do {
                if (count==5) return false;
                auto& arg=loop.args[count];
                if (cur.match(TK_LBRACK)) {
                    if (cur.kind()!=TK_IDENT) return false;
                    arg.name=cur.tok_str();
                    arg.len=cur.tok_len();
                    for (unsigned j=0; j<count; ++j)
                        if (loop.args[j].len && dev_streq(arg.name,arg.len,loop.args[j].name,loop.args[j].len))
                            return false;
                    ++cur.pos;
                    if (!cur.match(TK_RBRACK)) return false;
                }
                arg.size=decode(arg.constraint,sizeof(arg.constraint));
                if (!arg.size || !cur.match(TK_LPAREN)) return false;
                arg.begin=cur.pos;
                // The structural index pairs braces only. Bound nested
                // operand parentheses by the end of this asm statement.
                unsigned level=1;
                while (level && cur.pos<cur.end) {
                    if (cur.kind()==TK_LPAREN) ++level;
                    if (cur.kind()==TK_RPAREN) --level;
                    ++cur.pos;
                }
                arg.end=cur.pos-1;
                if (level || arg.begin>=arg.end) return false;
                ++count;
            } while (cur.match(TK_COMMA));
            if (!group) loop.outputs=count;
        }
        loop.inputs=count-loop.outputs;
        if (cur.match(TK_COLON) && cur.pos<cur.end) {
            char clobber[16];
            unsigned n=decode(clobber,sizeof(clobber));
            if (!dev_streq_cstr(clobber,n,"memory")) return false;
            loop.memory=true;
        }
        if (cur.pos!=cur.end || !loop.parse()) return false;

        // Early-clobber results must be distinct ordinary integer locals.
        // The W status register can be bound to an unsigned long.
        bool cas=loop.op==A64ExclusiveAsm::Cas;
        unsigned mem=loop.outputs-1, status=cas ? 0 : mem-1;
        int ids[3];
        for (unsigned j=0; j<mem; ++j) {
            const auto& arg=loop.args[j];
            cur.pos=arg.begin;
            if (arg.end!=arg.begin+1 || cur.kind()!=TK_IDENT) return false;
            int id=find_local(cur.tok_val(),cur.tok_str(),cur.tok_len());
            if (id<0) return false;
            for (unsigned i=0; i<j; ++i) if (ids[i]==id) return false;
            ids[j]=id;
            const auto& lv=sc->locals[id];
            const auto& t=env->types[lv.type_id];
            if (lv.kind || lv.known_kind>1 || !ty_is_int(t) || t.kind==TY_BOOL || t.is_atomic) return false;
            if (j==status) {
                if (t.size!=8 && (t.size!=4 || (cas && loop.width==8))) return false;
            } else if (t.size!=loop.width) return false;
        }

        // Evaluate each address/value just once, outside the retry path.
        for (unsigned j=mem; j<count; ++j) {
            cur.pos=loop.args[j].begin;
            cur.end=loop.args[j].end;
            ExprVal v;
            if (j!=mem) {
                v=gen_assign(depth+1);
            } else if (cur.match(TK_STAR)) {
                // gen_addr normally recovers a non-pointer dereference as
                // a byte lvalue. Never allow that recovery for an exclusive.
                ExprVal ptr=gen_unary(depth+1);
                const auto& t=env->types[ty_decay(*env,ptr.type_id)];
                if (t.kind!=TY_PTR) return false;
                v={t.base,true,0,0,env->types[t.base].addr_space};
            } else {
                if (cur.kind()==TK_IDENT) {
                    int id=find_local(cur.tok_val(),cur.tok_str(),cur.tok_len());
                    if (id<0 && find_global_sym_cached(cur.tok_val(),cur.tok_str(),cur.tok_len())<0)
                        return false;
                    if (cur.pos+1==cur.end)
                        for (unsigned i=0; i<mem; ++i) if (ids[i]==id) return false;
                }
                v=gen_addr(depth+1);
            }
            const auto& t=env->types[v.type_id];
            if (cur.pos!=cur.end || err_code || !ty_is_int(t) || t.kind==TY_BOOL) return false;
            if (j==mem && (!v.is_lval || v.bit_width || v.addr_space)) return false;
            if (cas && j==loop.outputs) {
                if (t.size!=8 && (loop.width==8 || t.size!=4)) return false;
            } else if (t.size!=loop.width) return false;
            if (j+1<count) a.push(RAX);
        }
        if (cas) a.pop(R10);
        a.pop(RCX);
        a.asm_barrier();
        loop.assemble(a);
        a.asm_barrier();
        // Publish every register output, including scratch values visible to C.
        auto save=[&](unsigned j, uint8_t reg) {
            auto& lv=sc->locals[ids[j]];
            if (reg!=RAX) a.mov_rr64(RAX,reg);
            emit_store(lv.type_id,RBP,lv.rbp_off);
            lv.known_kind=0;
        };
        bool fetch=loop.outputs==4;
        save(cas || fetch ? 1 : 0,RAX);
        if (fetch) save(0,R10);
        save(status,R11);
        ++const_memo_epoch;
        return true;
    }

    template<class Decoder>
    __device__ __noinline__ bool gen_a64_lse(const char* text, unsigned len, int depth, Decoder& decode) {
        A64LseAsm lse{};
        lse.text = text;
        lse.len = len;
        unsigned count = 0;
        for (unsigned group = 0; group < 2; ++group) {
            if (!cur.match(TK_COLON)) {
                if (group == 0) return false;
                break;
            }
            if (cur.pos < cur.end && cur.kind() != TK_COLON) {
                do {
                    if (count == 5) return false;
                    auto& arg = lse.args[count];
                    if (cur.match(TK_LBRACK)) {
                        if (cur.kind() != TK_IDENT) return false;
                        arg.name = cur.tok_str();
                        arg.len = cur.tok_len();
                        for (unsigned j = 0; j < count; ++j)
                            if (lse.args[j].len && dev_streq(arg.name, arg.len, lse.args[j].name, lse.args[j].len))
                                return false;
                        ++cur.pos;
                        if (!cur.match(TK_RBRACK)) return false;
                    }
                    arg.size = decode(arg.constraint, sizeof(arg.constraint));
                    if (!arg.size || !cur.match(TK_LPAREN)) return false;
                    arg.begin = cur.pos;
                    unsigned level = 1;
                    while (level && cur.pos < cur.end) {
                        if (cur.kind() == TK_LPAREN) ++level;
                        if (cur.kind() == TK_RPAREN) --level;
                        ++cur.pos;
                    }
                    arg.end = cur.pos - 1;
                    if (level || arg.begin >= arg.end) return false;
                    ++count;
                } while (cur.match(TK_COMMA));
            }
            if (group == 0) lse.outputs = count;
        }
        lse.inputs = count - lse.outputs;
        if (cur.match(TK_COLON) && cur.pos < cur.end) {
            do {
                char clobber[16];
                unsigned n = decode(clobber, sizeof(clobber));
                if (dev_streq_cstr(clobber, n, "memory")) lse.memory = true;
                else if (dev_streq_cstr(clobber, n, "cc")) lse.cc = true;
                else return false;
            } while (cur.match(TK_COMMA));
        }
        if (cur.pos != cur.end || !lse.parse()) return false;

        auto eval_mem = [&](const A64ExclusiveAsm::Operand& arg) -> bool {
            cur.pos = arg.begin; cur.end = arg.end;
            ExprVal v;
            if (cur.match(TK_STAR)) {
                ExprVal ptr = gen_unary(depth + 1);
                const auto& t = env->types[ty_decay(*env, ptr.type_id)];
                if (t.kind != TY_PTR) return false;
                v = {t.base, true, 0, 0, env->types[t.base].addr_space};
            } else {
                v = gen_addr(depth + 1);
            }
            const auto& t = env->types[v.type_id];
            return cur.pos == cur.end && !err_code && v.is_lval && !v.bit_width && !v.addr_space &&
                   ty_is_int(t) && t.kind != TY_BOOL && t.size == lse.width;
        };
        auto invalidate_local = [&](const A64ExclusiveAsm::Operand& arg) {
            if (arg.end == arg.begin + 1 && cur.kinds[arg.begin] == TK_IDENT) {
                cur.pos = arg.begin;
                int id = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (id >= 0 && sc->locals[id].known_kind <= 2) sc->locals[id].known_kind = 0;
            }
        };

        if (lse.kind == A64LseAsm::Store) {
            if (!eval_mem(lse.args[0])) return false;
            a.push(RAX);
            cur.pos = lse.args[1].begin; cur.end = lse.args[1].end;
            ExprVal iv = gen_assign(depth + 1);
            const auto& it = env->types[iv.type_id];
            if (cur.pos != cur.end || err_code || !ty_is_int(it) || it.size != lse.width) return false;
            a.pop(RCX);
            a.asm_barrier();
            lse.assemble(a);
            a.asm_barrier();
            ++const_memo_epoch;
            return true;
        }
        if (lse.kind == A64LseAsm::LoadOp) {
            cur.pos = lse.args[1].begin; cur.end = lse.args[1].end;
            ExprVal old_v = gen_addr(depth + 1);
            const auto& ot = env->types[old_v.type_id];
            if (cur.pos != cur.end || err_code || !old_v.is_lval || old_v.bit_width ||
                !ty_is_int(ot) || ot.size != lse.width) return false;
            a.push(RAX); // &old
            if (!eval_mem(lse.args[0])) return false;
            a.push(RAX); // &v
            cur.pos = lse.args[2].begin; cur.end = lse.args[2].end;
            ExprVal iv = gen_assign(depth + 1);
            const auto& it = env->types[iv.type_id];
            if (cur.pos != cur.end || err_code || !ty_is_int(it) || it.size != lse.width) return false;
            a.pop(RCX); // x3 = &v
            a.asm_barrier();
            lse.assemble(a);
            a.asm_barrier();
            a.pop(RCX); // x3 = &old
            emit_store(old_v.type_id, RCX, 0, old_v.addr_space);
            invalidate_local(lse.args[1]);
            ++const_memo_epoch;
            return true;
        }
        if (lse.kind == A64LseAsm::Cas) {
            cur.pos = lse.args[1].begin; cur.end = lse.args[1].end;
            ExprVal old_v = gen_addr(depth + 1);
            const auto& ot = env->types[old_v.type_id];
            if (cur.pos != cur.end || err_code || !old_v.is_lval || old_v.bit_width ||
                !ty_is_int(ot) || ot.size != lse.width) return false;
            a.push(RAX); // &old
            emit_load(old_v.type_id, RAX, 0, old_v.addr_space);
            a.push(RAX); // old_val
            if (!eval_mem(lse.args[0])) return false;
            a.push(RAX); // &v
            cur.pos = lse.args[2].begin; cur.end = lse.args[2].end;
            ExprVal nv = gen_assign(depth + 1);
            const auto& nt = env->types[nv.type_id];
            if (cur.pos != cur.end || err_code || !ty_is_int(nt) || nt.size != lse.width) return false;
            a.pop(RCX); // x3 = &v
            a.pop(R10); // x10 = old_val
            a.asm_barrier();
            a.a64_system(0xaa0a03e9u); // mov x9, x10
            lse.assemble(a);
            a.asm_barrier();
            a.pop(RCX); // x3 = &old
            emit_store(old_v.type_id, RCX, 0, old_v.addr_space);
            invalidate_local(lse.args[1]);
            ++const_memo_epoch;
            return true;
        }
        if (lse.kind == A64LseAsm::DecIfPos) {
            // Evaluate [v] address before mutating [ret] (which is v itself in atomic64_dec_if_positive).
            cur.pos = lse.args[0].begin; cur.end = lse.args[0].end;
            ExprVal ret_v = gen_addr(depth + 1);
            const auto& rt = env->types[ret_v.type_id];
            if (cur.pos != cur.end || err_code || !ret_v.is_lval || ret_v.bit_width ||
                (rt.kind != TY_PTR && !ty_is_int(rt)) || rt.size != 8) return false;
            a.push(RAX); // &ret
            cur.pos = lse.args[2].begin; cur.end = lse.args[2].end;
            ExprVal tmp_v = gen_addr(depth + 1);
            const auto& tt = env->types[tmp_v.type_id];
            if (cur.pos != cur.end || err_code || !tmp_v.is_lval || tmp_v.bit_width ||
                !ty_is_int(tt) || tt.size != 8) return false;
            a.push(RAX); // &tmp
            if (!eval_mem(lse.args[1])) return false;
            a.mov_rr64(RCX, RAX); // x3 = &v->counter
            a.asm_barrier();
            lse.assemble(a);
            a.asm_barrier();
            a.pop(RCX); // x3 = &tmp
            a.a64_system(0xf9000069u); // str x9, [x3]
            a.pop(RCX); // x3 = &ret
            emit_store(ret_v.type_id, RCX, 0, ret_v.addr_space);
            invalidate_local(lse.args[0]);
            invalidate_local(lse.args[2]);
            ++const_memo_epoch;
            return true;
        }
        if (lse.kind == A64LseAsm::Casp) {
            ExprVal old_v[2];
            int32_t old_addr_slot[2], old_val_slot[2];
            for (unsigned i = 0; i < 2; ++i) {
                cur.pos = lse.args[i].begin; cur.end = lse.args[i].end;
                old_v[i] = gen_addr(depth + 1);
                const auto& ot = env->types[old_v[i].type_id];
                if (cur.pos != cur.end || err_code || !old_v[i].is_lval || old_v[i].bit_width ||
                    !ty_is_int(ot) || ot.size != 8) return false;
                old_addr_slot[i] = alloc_stack(8, 8);
                a.mov_mr64(RBP, old_addr_slot[i], RAX);
                emit_load(old_v[i].type_id, RAX, 0, old_v[i].addr_space);
                old_val_slot[i] = alloc_stack(8, 8);
                a.mov_mr64(RBP, old_val_slot[i], RAX);
            }
            cur.pos = lse.args[2].begin; cur.end = lse.args[2].end;
            ExprVal mv;
            if (cur.match(TK_STAR)) {
                ExprVal ptr = gen_unary(depth + 1);
                const auto& pt = env->types[ty_decay(*env, ptr.type_id)];
                if (pt.kind != TY_PTR) return false;
                mv = {pt.base, true, 0, 0, env->types[pt.base].addr_space};
            } else mv = gen_addr(depth + 1);
            if (cur.pos != cur.end || err_code || !mv.is_lval || mv.bit_width || mv.addr_space ||
                env->types[mv.type_id].size != 16) return false;
            int32_t v_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, v_slot, RAX);
            int32_t new_slot[2];
            for (unsigned i = 0; i < 2; ++i) {
                cur.pos = lse.args[3 + i].begin; cur.end = lse.args[3 + i].end;
                ExprVal nv = gen_assign(depth + 1);
                const auto& nt = env->types[ty_decay(*env, nv.type_id)];
                if (cur.pos != cur.end || err_code || !ty_is_int(nt) || nt.size != 8) return false;
                new_slot[i] = alloc_stack(8, 8);
                a.mov_mr64(RBP, new_slot[i], RAX);
            }
            a.asm_barrier();
            a.mov_rm64(RDI, RBP, old_val_slot[0]); // x0 = old1
            a.mov_rm64(RSI, RBP, old_val_slot[1]); // x1 = old2
            a.mov_rm64(RDX, RBP, new_slot[0]);     // x2 = new1
            a.mov_rm64(RCX, RBP, new_slot[1]);     // x3 = new2
            a.mov_rm64(RAX, RBP, v_slot);          // x8 = &v
            a.a64_system(lse.acquire ? 0x4860fd02u : 0x48207d02u); // caspal / casp x0, x1, x2, x3, [x8]
            a.mov_mr64(RBP, old_val_slot[0], RDI);
            a.mov_mr64(RBP, old_val_slot[1], RSI);
            a.asm_barrier();
            for (unsigned i = 0; i < 2; ++i) {
                a.mov_rm64(RAX, RBP, old_val_slot[i]);
                a.mov_rm64(RCX, RBP, old_addr_slot[i]);
                emit_store(old_v[i].type_id, RCX, 0, old_v[i].addr_space);
                invalidate_local(lse.args[i]);
            }
            ++const_memo_epoch;
            return true;
        }
        return false;
    }

    // Parse a 0-operand instruction line inside ALTERNATIVE(): barrier, `.inst <expr>`,
    // or operand-free system instruction.
    __device__ __noinline__ bool a64_parse_alt_simple_word(const char* s, unsigned n, uint32_t& out) {
        a64_trim_span(s, n);
        if (!n) return false;
        unsigned w = a64_barrier(s, n, env->compile_flags & CF_A64_AS_V85);
        if (w) { out = w; return true; }
        if (n > 6 && dev_streq_cstr(s, 5, ".inst") && (s[5] == ' ' || s[5] == '\t')) {
            return a64_eval_u32_expr(s + 6, n - 6, out);
        }
        A64SysInsn sys = A64SysReg{s, n, 0}.parse();
        if (sys.word && sys.operand == A64SysInsn::None) { out = sys.word; return true; }
        return false;
    }

    // Non-goto Linux arm64 ALTERNATIVE(...) inline asm:
    //   - Single-insn system reg alternatives (__kern_my_cpu_offset, set_my_cpu_offset)
    //   - 1..5-insn barrier / .inst alternatives (SET_PSTATE_PAN/TCO, spec_bar, errata)
    //   - Double ALTERNATIVE in __raw_read{b,h,l,q} (nop->dmb osh + ldr->ldar)
    //   - ARM64_LSE_ATOMIC_INSN in __xchg_case_* (ll/sc -> swp + nops)
    template<class Decoder>
    __device__ __noinline__ bool gen_a64_alternative(const char* text, unsigned len, int depth, Decoder& decode) {
        unsigned pos = 0;
        A64AltBlock blk = a64_split_alternative(text, len, pos);
        if (!blk.ok) {
            // Non-goto Linux ALTERNATIVE_CB(oldinstr, cpucap, cb):
            //   - 0-operand oldinstr (e.g. pmr_sync: `dsb sy`)
            //   - 1-output `=r` movz/movk sequence (vgic_ich_vtr, vgic_ich_hcr_trap_bits, __invalidate_icache_max_range)
            //   - 1-inout `+r` __kern_hyp_va 5-insn sequence
            pos = 0;
            A64AltCbBlock cb = a64_split_alternative_cb(text, len, pos);
            if (!cb.ok || pos != len) return false;
            uint32_t cap = 0;
            if (!a64_eval_u32_expr(cb.cap_s, cb.cap_n, cap) || !(cap & 0x8000u) || cap > 0xFFFFu) return false;
            int cb_sid = tu_find_sym(*env, cur.src, env->sym_hash, fnv1a_hash(cb.cb_s, cb.cb_n), cb.cb_s, cb.cb_n);
            if (cb_sid < 0 || env->syms[cb_sid].kind != SYM_FUNC) return false;

            auto alloc_cb_site = [&](unsigned n_old) -> unsigned {
                unsigned base = tu_alloc_asm_text(*env, sizeof(A64JumpSite) + 3);
                if (base == UINT32_MAX) return 0;
                unsigned id = ((base + 3) & ~3u) + 1;
                A64JumpSite site{};
                site.key = (uint32_t)cb_sid;
                site.pc = UINT32_MAX;
                site.target = UINT32_MAX;
                site.capability = cap;
                site.alt_pc = UINT32_MAX;
                site.orig_len = (uint8_t)(n_old * 4u);
                site.alt_len = 0;
                a64_jump_site(*env, id) = site;
                return id;
            };

            uint32_t old_w[5];
            unsigned n_old = 0, lp = 0;
            bool simple_ok = true;
            while (lp < cb.old_n) {
                unsigned ls = lp;
                while (lp < cb.old_n && cb.old_s[lp] != '\n') ++lp;
                const char* ln = cb.old_s + ls; unsigned ll = lp - ls;
                if (lp < cb.old_n) ++lp;
                a64_trim_span(ln, ll);
                if (!ll) continue;
                if (n_old >= 5 || !a64_parse_alt_simple_word(ln, ll, old_w[n_old])) { simple_ok = false; break; }
                ++n_old;
            }
            if (simple_ok && n_old) {
                if (cur.kind() == TK_COLON) {
                    if (!cur.match(TK_COLON) || !cur.match(TK_COLON)) return false;
                    if (cur.match(TK_COLON) && cur.pos < cur.end) {
                        char cl[16];
                        unsigned cln = decode(cl, sizeof(cl));
                        if (!dev_streq_cstr(cl, cln, "memory")) return false;
                    }
                }
                if (cur.pos != cur.end) return false;
                unsigned id = alloc_cb_site(n_old);
                if (!id) return false;
                a.asm_barrier();
                a.a64_system(old_w[0], id, 1);
                for (unsigned k = 1; k < n_old; ++k) a.a64_system(old_w[k]);
                a.asm_barrier();
                ++const_memo_epoch;
                return true;
            }

            // Collect non-empty trimmed lines of oldinstr for 1-operand KVM callbacks.
            const char* lns[6]; unsigned lls[6]; unsigned nl = 0;
            lp = 0;
            while (lp < cb.old_n) {
                unsigned ls = lp;
                while (lp < cb.old_n && cb.old_s[lp] != '\n') ++lp;
                const char* ln = cb.old_s + ls; unsigned ll = lp - ls;
                if (lp < cb.old_n) ++lp;
                a64_trim_span(ln, ll);
                if (!ll) continue;
                if (nl >= 6) return false;
                lns[nl] = ln; lls[nl] = ll; ++nl;
            }
            auto tok_match = [](const char* s, unsigned n, const char* pat) -> bool {
                unsigned i = 0, j = 0;
                while (pat[j]) {
                    if (pat[j] == ' ') {
                        while (i < n && (s[i] == ' ' || s[i] == '\t')) ++i;
                        ++j;
                    } else {
                        if (i >= n || s[i++] != pat[j++]) return false;
                    }
                }
                while (i < n && (s[i] == ' ' || s[i] == '\t')) ++i;
                return i == n;
            };

            bool is_inout = false;
            n_old = 0;
            if ((nl == 1 || nl == 2 || nl == 4) && tok_match(lns[0], lls[0], "movz %0 , #0")) {
                old_w[0] = 0xd2800008u; // movz x8, #0
                n_old = 1;
                if (nl >= 2 && tok_match(lns[1], lls[1], "movk %0 , #0 , lsl #16")) {
                    old_w[1] = 0xf2a00008u; n_old = 2;
                }
                if (nl == 4 && n_old == 2 &&
                    tok_match(lns[2], lls[2], "movk %0 , #0 , lsl #32") &&
                    tok_match(lns[3], lls[3], "movk %0 , #0 , lsl #48")) {
                    old_w[2] = 0xf2c00008u; old_w[3] = 0xf2e00008u; n_old = 4;
                }
                if (n_old != nl) n_old = 0;
            } else if (nl == 5 &&
                       tok_match(lns[0], lls[0], "and %0 , %0 , #1") &&
                       tok_match(lns[1], lls[1], "ror %0 , %0 , #1") &&
                       tok_match(lns[2], lls[2], "add %0 , %0 , #0") &&
                       (tok_match(lns[3], lls[3], "add %0 , %0 , #0 , lsl 12") ||
                        tok_match(lns[3], lls[3], "add %0 , %0 , #0 , lsl #12")) &&
                       tok_match(lns[4], lls[4], "ror %0 , %0 , #63")) {
                old_w[0] = 0x92400108u; // and x8, x8, #1
                old_w[1] = 0x93c80508u; // ror x8, x8, #1
                old_w[2] = 0x91000108u; // add x8, x8, #0
                old_w[3] = 0x91400108u; // add x8, x8, #0, lsl #12
                old_w[4] = 0x93c8fd08u; // ror x8, x8, #63
                n_old = 5;
                is_inout = true;
            }
            if (!n_old) return false;
            char oc[8];
            if (!cur.match(TK_COLON)) return false;
            unsigned on = decode(oc, sizeof(oc));
            if (is_inout ? !dev_streq_cstr(oc, on, "+r") : !dev_streq_cstr(oc, on, "=r")) return false;
            if (!cur.match(TK_LPAREN)) return false;
            unsigned dst_beg = cur.pos;
            ExprVal dst = gen_addr(depth + 1);
            unsigned dst_end = cur.pos;
            const TypeRec& dt = env->types[dst.type_id];
            if (!dst.is_lval || dst.bit_width || (!ty_is_int(dt) && dt.kind != TY_PTR) ||
                dt.size != 8 || !cur.match(TK_RPAREN)) return false;
            if (cur.match(TK_COLON)) {
                if (cur.pos < cur.end && cur.kind() != TK_COLON) return false;
                if (cur.match(TK_COLON) && cur.pos < cur.end) {
                    char cl[16];
                    unsigned cln = decode(cl, sizeof(cl));
                    if (!dev_streq_cstr(cl, cln, "memory")) return false;
                }
            }
            if (cur.pos != cur.end) return false;
            unsigned id = alloc_cb_site(n_old);
            if (!id) return false;
            int32_t dst_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, dst_slot, RAX);
            if (is_inout) emit_load(dst.type_id, RAX, 0, dst.addr_space);
            a.asm_barrier();
            a.a64_system(old_w[0], id, 1);
            for (unsigned k = 1; k < n_old; ++k) a.a64_system(old_w[k]);
            a.asm_barrier();
            a.mov_rm64(RCX, RBP, dst_slot);
            emit_store(dst.type_id, RCX, 0, dst.addr_space);
            if (dst_beg + 1 == dst_end && cur.kinds[dst_beg] == TK_IDENT) {
                int lid = find_local(cur.vals[dst_beg], cur.src + cur.offs[dst_beg], cur.lens[dst_beg]);
                if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
            }
            ++const_memo_epoch;
            return true;
        }
        uint32_t cap1 = 0;
        if (!a64_eval_u32_expr(blk.cap_s, blk.cap_n, cap1) || cap1 >= 32768u) return false;

        auto alloc_alt_site = [&](uint32_t cap, unsigned nw, const uint32_t* words) -> unsigned {
            unsigned base = tu_alloc_asm_text(*env, sizeof(A64JumpSite) + 3);
            if (base == UINT32_MAX) return 0;
            unsigned id = ((base + 3) & ~3u) + 1;
            A64JumpSite site{};
            site.key = UINT32_MAX;
            site.pc = UINT32_MAX;
            site.target = UINT32_MAX;
            site.capability = 0x10000u | cap;
            site.alt_pc = UINT32_MAX;
            site.orig_len = (uint8_t)(nw * 4u);
            site.alt_len = (uint8_t)(nw * 4u);
            for (unsigned k = 0; k < nw; ++k) site.alt_words[k] = words[k];
            a64_jump_site(*env, id) = site;
            return id;
        };

        // Case 0: KVM nVHE hyp_spin_lock / hyp_spin_unlock (ARM64_LSE_ATOMIC_INSN).
        {
            A64HypSpinAsm hs{};
            if (hs.parse(text, len)) {
                A64ExclusiveAsm::Operand args[5];
                unsigned count = 0, n_out = 0;
                for (unsigned group = 0; group < 2; ++group) {
                    if (!cur.match(TK_COLON)) return false;
                    if (cur.pos < cur.end && cur.kind() != TK_COLON) {
                        do {
                            if (count >= 5) return false;
                            auto& arg = args[count];
                            arg.name = nullptr; arg.len = 0;
                            arg.size = decode(arg.constraint, sizeof(arg.constraint));
                            if (!arg.size || !cur.match(TK_LPAREN)) return false;
                            arg.begin = cur.pos;
                            unsigned level = 1;
                            while (level && cur.pos < cur.end) {
                                if (cur.kind() == TK_LPAREN) ++level;
                                if (cur.kind() == TK_RPAREN) --level;
                                ++cur.pos;
                            }
                            arg.end = cur.pos - 1;
                            if (level || arg.begin >= arg.end) return false;
                            ++count;
                        } while (cur.match(TK_COMMA));
                    }
                    if (group == 0) n_out = count;
                }
                if (!cur.match(TK_COLON)) return false;
                char cl[16];
                unsigned cln = decode(cl, sizeof(cl));
                if (!dev_streq_cstr(cl, cln, "memory") || cur.pos != cur.end) return false;

                auto eval_mem_arg = [&](const A64ExclusiveAsm::Operand& op) -> bool {
                    cur.pos = op.begin; cur.end = op.end;
                    ExprVal mv;
                    if (cur.match(TK_STAR)) {
                        ExprVal ptr = gen_unary(depth + 1);
                        const auto& pt = env->types[ty_decay(*env, ptr.type_id)];
                        if (pt.kind != TY_PTR) return false;
                        mv = {pt.base, true, 0, 0, env->types[pt.base].addr_space};
                    } else mv = gen_addr(depth + 1);
                    return cur.pos == cur.end && !err_code && mv.is_lval && !mv.bit_width;
                };

                if (hs.kind == A64HypSpinAsm::Unlock) {
                    if (n_out != 2 || count != 2 ||
                        !dev_streq_cstr(args[0].constraint, args[0].size, "=Q") ||
                        !dev_streq_cstr(args[1].constraint, args[1].size, "=&r")) return false;
                    if (!eval_mem_arg(args[0])) return false;
                    unsigned id = alloc_alt_site(hs.cap, hs.n_words, hs.alt_words);
                    if (!id) return false;
                    a.mov_rr64(RCX, RAX); // x3 = &lock->owner
                    a.asm_barrier();
                    a.a64_system(hs.orig_words[0], id, 1);
                    for (unsigned k = 1; k < hs.n_words; ++k) a.a64_system(hs.orig_words[k]);
                    a.asm_barrier();
                    if (args[1].begin + 1 == args[1].end && cur.kinds[args[1].begin] == TK_IDENT) {
                        int lid = find_local(cur.vals[args[1].begin], cur.src + cur.offs[args[1].begin], cur.lens[args[1].begin]);
                        if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
                    }
                    ++const_memo_epoch;
                    return true;
                }
                if (hs.kind == A64HypSpinAsm::Lock) {
                    if (n_out != 4 || count != 5 ||
                        !dev_streq_cstr(args[0].constraint, args[0].size, "=&r") ||
                        !dev_streq_cstr(args[1].constraint, args[1].size, "=&r") ||
                        !dev_streq_cstr(args[2].constraint, args[2].size, "=&r") ||
                        !dev_streq_cstr(args[3].constraint, args[3].size, "+Q") ||
                        !dev_streq_cstr(args[4].constraint, args[4].size, "Q")) return false;
                    if (!eval_mem_arg(args[3])) return false;
                    int32_t lock_slot = alloc_stack(8, 8);
                    a.mov_mr64(RBP, lock_slot, RAX);
                    if (!eval_mem_arg(args[4])) return false;
                    unsigned id = alloc_alt_site(hs.cap, hs.n_words, hs.alt_words);
                    if (!id) return false;
                    a.mov_rr64(R8, RAX);              // x4 = &lock->owner
                    a.mov_rm64(RCX, RBP, lock_slot);  // x3 = &lock
                    a.asm_barrier();
                    a.a64_system(hs.orig_words[0], id, 1);
                    for (unsigned k = 1; k < hs.n_words; ++k) a.a64_system(hs.orig_words[k]);
                    a.a64_system(0x4ac84109u); // eor w9, w8, w8, ror #16
                    a.a64_system(0x340000c9u); // cbz w9, 3f
                    a.a64_system(0xd50320bfu); // sevl
                    a.a64_system(0xd503205fu); // 2: wfe
                    a.a64_system(0x485ffc8au); // ldaxrh w10, [x4]
                    a.a64_system(0x4a484149u); // eor w9, w10, w8, lsr #16
                    a.a64_system(0x35ffffa9u); // cbnz w9, 2b
                    a.asm_barrier();
                    for (unsigned oi = 0; oi < 3; ++oi) {
                        if (args[oi].begin + 1 == args[oi].end && cur.kinds[args[oi].begin] == TK_IDENT) {
                            int lid = find_local(cur.vals[args[oi].begin], cur.src + cur.offs[args[oi].begin], cur.lens[args[oi].begin]);
                            if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
                        }
                    }
                    ++const_memo_epoch;
                    return true;
                }
            }
        }

        // Case A: Double ALTERNATIVE (__raw_read{b,h,l,q}: nop->dmb osh + ldr->ldar).
        if (pos < len) {
            A64AltBlock blk2 = a64_split_alternative(text, len, pos);
            uint32_t cap2 = 0, w1_old = 0, w1_new = 0;
            if (!blk2.ok || pos != len || !a64_eval_u32_expr(blk2.cap_s, blk2.cap_n, cap2) || cap2 >= 32768u)
                return false;
            if (!a64_parse_alt_simple_word(blk.old_s, blk.old_n, w1_old) ||
                !a64_parse_alt_simple_word(blk.new_s, blk.new_n, w1_new)) return false;
            auto match_io = [&](const char* o, unsigned on, const char* nw, unsigned nn) -> unsigned {
                if (dev_streq_cstr(o, on, "ldrb %w0, [%1]") && dev_streq_cstr(nw, nn, "ldarb %w0, [%1]")) return 1;
                if (dev_streq_cstr(o, on, "ldrh %w0, [%1]") && dev_streq_cstr(nw, nn, "ldarh %w0, [%1]")) return 2;
                if (dev_streq_cstr(o, on, "ldr %w0, [%1]") && dev_streq_cstr(nw, nn, "ldar %w0, [%1]")) return 4;
                if ((dev_streq_cstr(o, on, "ldr %0, [%1]") || dev_streq_cstr(o, on, "ldr %x0, [%1]")) &&
                    (dev_streq_cstr(nw, nn, "ldar %0, [%1]") || dev_streq_cstr(nw, nn, "ldar %x0, [%1]"))) return 8;
                return 0;
            };
            unsigned width = match_io(blk2.old_s, blk2.old_n, blk2.new_s, blk2.new_n);
            if (!width) return false;
            char oc[8], ic[8];
            if (!cur.match(TK_COLON) || decode(oc, sizeof(oc)) != 2 || oc[0] != '=' || oc[1] != 'r' ||
                !cur.match(TK_LPAREN)) return false;
            ExprVal dst = gen_addr(depth + 1);
            const auto& dt = env->types[dst.type_id];
            if (!dst.is_lval || dst.bit_width || !ty_is_int(dt) || dt.size != width ||
                !cur.match(TK_RPAREN) || !cur.match(TK_COLON) ||
                decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' || !cur.match(TK_LPAREN)) return false;
            a.push(RAX); // &val
            ExprVal addr = gen_assign(depth + 1);
            const auto& at = env->types[ty_decay(*env, addr.type_id)];
            if ((at.kind != TY_PTR && (!ty_is_int(at) || at.size != 8)) || !cur.match(TK_RPAREN)) return false;
            if (cur.match(TK_COLON)) {
                char cl[16];
                unsigned cn = decode(cl, sizeof(cl));
                if (!dev_streq_cstr(cl, cn, "memory")) return false;
            }
            if (cur.pos != cur.end) return false;
            unsigned size = width == 8 ? 3u : width == 4 ? 2u : width == 2 ? 1u : 0u;
            uint32_t ldr_w = (size << 30) | 0x39400068u;  // ldr[b|h] w8/x8, [x3]
            uint32_t ldar_w = (size << 30) | 0x08dffc68u; // ldar[b|h] w8/x8, [x3]
            unsigned id1 = alloc_alt_site(cap1, 1, &w1_new);
            unsigned id2 = alloc_alt_site(cap2, 1, &ldar_w);
            if (!id1 || !id2) return false;
            a.mov_rr64(RCX, RAX); // x3 = addr
            a.asm_barrier();
            a.a64_system(w1_old, id1, 1);
            a.a64_system(ldr_w, id2, 1);
            a.asm_barrier();
            a.pop(RCX);
            emit_store(dst.type_id, RCX, 0, dst.addr_space);
            ++const_memo_epoch;
            return true;
        }

        // Case B: __xchg_case_* (ARM64_LSE_ATOMIC_INSN: ll/sc -> swp + nops).
        {
            A64XchgAltAsm xchg{};
            if (xchg.parse(blk.old_s, blk.old_n, blk.new_s, blk.new_n)) {
                A64ExclusiveAsm::Operand args[4];
                unsigned count = 0;
                for (unsigned group = 0; group < 2; ++group) {
                    if (!cur.match(TK_COLON)) return false;
                    do {
                        if (count == 4) return false;
                        auto& arg = args[count];
                        arg.name = nullptr; arg.len = 0;
                        arg.size = decode(arg.constraint, sizeof(arg.constraint));
                        if (!arg.size || !cur.match(TK_LPAREN)) return false;
                        arg.begin = cur.pos;
                        unsigned level = 1;
                        while (level && cur.pos < cur.end) {
                            if (cur.kind() == TK_LPAREN) ++level;
                            if (cur.kind() == TK_RPAREN) --level;
                            ++cur.pos;
                        }
                        arg.end = cur.pos - 1;
                        if (level || arg.begin >= arg.end) return false;
                        ++count;
                    } while (cur.match(TK_COMMA));
                }
                if (count != 4 ||
                    !dev_streq_cstr(args[0].constraint, args[0].size, "=&r") ||
                    !dev_streq_cstr(args[1].constraint, args[1].size, "=&r") ||
                    !dev_streq_cstr(args[2].constraint, args[2].size, "+Q") ||
                    !dev_streq_cstr(args[3].constraint, args[3].size, "r")) return false;
                if (cur.match(TK_COLON) && cur.pos < cur.end) {
                    char cl[16];
                    unsigned cn = decode(cl, sizeof(cl));
                    if (!dev_streq_cstr(cl, cn, "memory")) return false;
                }
                if (cur.pos != cur.end) return false;
                cur.pos = args[0].begin; cur.end = args[0].end;
                ExprVal ret_v = gen_addr(depth + 1);
                const auto& rt = env->types[ret_v.type_id];
                if (cur.pos != cur.end || err_code || !ret_v.is_lval || ret_v.bit_width ||
                    !ty_is_int(rt) || rt.size != xchg.width) return false;
                a.push(RAX); // &ret
                cur.pos = args[2].begin; cur.end = args[2].end;
                ExprVal mem_v;
                if (cur.match(TK_STAR)) {
                    ExprVal ptr = gen_unary(depth + 1);
                    const auto& pt = env->types[ty_decay(*env, ptr.type_id)];
                    if (pt.kind != TY_PTR) return false;
                    mem_v = {pt.base, true, 0, 0, env->types[pt.base].addr_space};
                } else mem_v = gen_addr(depth + 1);
                const auto& mt = env->types[mem_v.type_id];
                if (cur.pos != cur.end || err_code || !mem_v.is_lval || mem_v.bit_width ||
                    !ty_is_int(mt) || mt.size != xchg.width) return false;
                a.push(RAX); // &mem
                cur.pos = args[3].begin; cur.end = args[3].end;
                ExprVal xv = gen_assign(depth + 1);
                const auto& xt = env->types[xv.type_id];
                if (cur.pos != cur.end || err_code || !ty_is_int(xt) || xt.size != xchg.width) return false;
                unsigned id = alloc_alt_site(cap1, xchg.n_words, xchg.alt_words);
                if (!id) return false;
                a.pop(RCX); // x3 = &mem
                a.asm_barrier();
                a.a64_system(xchg.orig_words[0], id, 1);
                for (unsigned k = 1; k < xchg.n_words; ++k) a.a64_system(xchg.orig_words[k]);
                a.a64_system(0xaa0903e8u); // mov x8, x9
                a.asm_barrier();
                a.pop(RCX); // x3 = &ret
                emit_store(ret_v.type_id, RCX, 0, ret_v.addr_space);
                if (args[0].end == args[0].begin + 1 && cur.kinds[args[0].begin] == TK_IDENT) {
                    cur.pos = args[0].begin;
                    int lid = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                    if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
                }
                ++const_memo_epoch;
                return true;
            }
        }

        // Case C: Single-insn (or 2-insn barrier + sysreg) system-register alternative
        // (e.g. __kern_my_cpu_offset, set_my_cpu_offset, arch_timer_read_cntvct_el0).
        A64SysInsn old_sys = A64SysReg{blk.old_s, blk.old_n, 0}.parse();
        A64SysInsn new_sys = A64SysReg{blk.new_s, blk.new_n, 0}.parse();
        uint32_t lead_old = 0u, lead_new = 0u;
        bool has_lead = false;
        if (!old_sys.word || !new_sys.word) {
            auto parse_lead_sys = [&](const char* s, unsigned n, uint32_t& lead, A64SysInsn& insn) -> bool {
                unsigned nl = 0;
                while (nl < n && s[nl] != '\n') ++nl;
                if (nl >= n) return false;
                const char* l1 = s; unsigned l1n = nl;
                a64_trim_span(l1, l1n);
                if (!l1n || !a64_parse_alt_simple_word(l1, l1n, lead)) return false;
                const char* rest = s + nl + 1; unsigned rn = n - (nl + 1);
                a64_trim_span(rest, rn);
                if (!rn) return false;
                insn = A64SysReg{rest, rn, 0}.parse();
                return insn.word != 0;
            };
            A64SysInsn o2{}, n2{};
            if (parse_lead_sys(blk.old_s, blk.old_n, lead_old, o2) &&
                parse_lead_sys(blk.new_s, blk.new_n, lead_new, n2)) {
                old_sys = o2;
                new_sys = n2;
                has_lead = true;
            }
        }
        if (old_sys.word && new_sys.word && old_sys.operand == new_sys.operand &&
            old_sys.operand != A64SysInsn::None) {
            bool read = old_sys.operand == A64SysInsn::Output;
            char cc[8];
            if (!cur.match(TK_COLON) || (!read && !cur.match(TK_COLON))) return false;
            unsigned n = decode(cc, sizeof(cc));
            bool ok = read ? dev_streq_cstr(cc, n, "=r")
                           : (dev_streq_cstr(cc, n, "r") || dev_streq_cstr(cc, n, "rZ"));
            if (!ok || !cur.match(TK_LPAREN)) return false;
            ExprVal value = read ? gen_addr(depth + 1) : gen_assign(depth + 1);
            const TypeRec& t = env->types[value.type_id];
            if (!ty_is_int(t) || !(t.size == 8 || (read && t.size == 4)) ||
                (read && (!value.is_lval || value.bit_width)) || !cur.match(TK_RPAREN))
                return false;
            if (read && cur.match(TK_COLON)) {
                // Allow either empty inputs or one unreferenced "Q" barrier hazard
                // (e.g. __kern_my_cpu_offset's `"Q" (*(const unsigned long *)current_stack_pointer)`).
                if (cur.pos < cur.end && cur.kind() != TK_COLON) {
                    char ic[8];
                    unsigned in = decode(ic, sizeof(ic));
                    if (!dev_streq_cstr(ic, in, "Q") || !cur.match(TK_LPAREN)) return false;
                    unsigned level = 1;
                    while (level && cur.pos < cur.end) {
                        if (cur.kind() == TK_LPAREN) ++level;
                        if (cur.kind() == TK_RPAREN) --level;
                        ++cur.pos;
                    }
                    if (level) return false;
                }
                if (cur.match(TK_COLON) && cur.pos < cur.end) {
                    char cl[16];
                    unsigned cn = decode(cl, sizeof(cl));
                    if (!dev_streq_cstr(cl, cn, "memory")) return false;
                }
            } else if (!read && cur.match(TK_COLON) && cur.pos < cur.end) {
                char cl[16];
                unsigned cn = decode(cl, sizeof(cl));
                if (!dev_streq_cstr(cl, cn, "memory")) return false;
            }
            if (cur.pos != cur.end) return false;
            uint32_t nw_buf[2] = { has_lead ? lead_new : new_sys.word, new_sys.word };
            unsigned id = alloc_alt_site(cap1, has_lead ? 2u : 1u, nw_buf);
            if (!id) return false;
            if (read) a.mov_rr64(RCX, RAX);
            a.asm_barrier();
            if (has_lead) {
                a.a64_system(lead_old, id, 1);
                a.a64_system(old_sys.word);
            } else {
                a.a64_system(old_sys.word, id, 1);
            }
            a.asm_barrier();
            if (read) emit_store(value.type_id, RCX, 0, value.addr_space);
            ++const_memo_epoch;
            return true;
        }

        // Case D: 1..5-insn operand-free barrier / .inst alternative
        // (SET_PSTATE_PAN, SET_PSTATE_TCO, spec_bar, errata dmb/isb).
        auto split_words = [&](const char* s, unsigned n, uint32_t out[5]) -> unsigned {
            unsigned cnt = 0, p = 0;
            while (p < n) {
                unsigned ls = p;
                while (p < n && s[p] != '\n') ++p;
                const char* line = s + ls;
                unsigned ln = p - ls;
                if (p < n) ++p;
                a64_trim_span(line, ln);
                if (!ln) continue;
                if (cnt == 5 || !a64_parse_alt_simple_word(line, ln, out[cnt])) return 0;
                ++cnt;
            }
            return cnt;
        };
        uint32_t ow[5], nw[5];
        unsigned no = split_words(blk.old_s, blk.old_n, ow);
        unsigned nn = split_words(blk.new_s, blk.new_n, nw);
        if (no && no == nn) {
            if (cur.kind() == TK_COLON) {
                if (!cur.match(TK_COLON) || !cur.match(TK_COLON)) return false;
                if (cur.match(TK_COLON) && cur.pos < cur.end) {
                    char cl[16];
                    unsigned cn = decode(cl, sizeof(cl));
                    if (!dev_streq_cstr(cl, cn, "memory")) return false;
                }
            }
            if (cur.pos != cur.end) return false;
            unsigned id = alloc_alt_site(cap1, no, nw);
            if (!id) return false;
            a.asm_barrier();
            a.a64_system(ow[0], id, 1);
            for (unsigned k = 1; k < no; ++k) a.a64_system(ow[k]);
            a.asm_barrier();
            return true;
        }
        return false;
    }

    // Linux arm64 __ex_table inline asm (__get_mem_asm / __put_mem_asm / load_unaligned_zeropad).
    template<class Decoder>
    __device__ __noinline__ bool gen_a64_extable(const char* text, unsigned len, bool is_goto, int depth, Decoder& decode) {
        A64ExtableAsm ex{};
        if (!ex.parse(text, len)) return false;

        auto alloc_ex_site = [&](uint8_t orig_len = 4) -> unsigned {
            unsigned base = tu_alloc_asm_text(*env, sizeof(A64JumpSite) + 3);
            if (base == UINT32_MAX) return 0;
            unsigned id = ((base + 3) & ~3u) + 1;
            A64JumpSite site{};
            site.key = UINT32_MAX;
            site.addend = ex.ex_data;
            site.pc = UINT32_MAX;
            site.target = UINT32_MAX;
            site.capability = 0x40000u | ex.ex_type;
            site.alt_pc = UINT32_MAX;
            site.orig_len = orig_len;
            site.alt_len = 0;
            site.alt_words[0] = ex.insn_word;
            a64_jump_site(*env, id) = site;
            return id;
        };

        char oc[8], ic[8];
        if (ex.kind == A64ExtableAsm::CacheMaint) {
            if (is_goto) return false;
            if (!cur.match(TK_COLON) || decode(oc, sizeof(oc)) != 2 ||
                oc[0] != '=' || oc[1] != 'r' || !cur.match(TK_LPAREN)) return false;
            unsigned res_beg = cur.pos;
            ExprVal res_lv = gen_addr(depth + 1);
            unsigned res_end = cur.pos;
            const auto& rt = env->types[res_lv.type_id];
            if (!res_lv.is_lval || res_lv.bit_width || !ty_is_int(rt) || rt.size != 4 ||
                !cur.match(TK_RPAREN) || !cur.match(TK_COLON)) return false;
            int32_t res_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, res_slot, RAX);
            if (decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' || !cur.match(TK_LPAREN)) return false;
            ExprVal addr = gen_assign(depth + 1);
            const auto& at = env->types[ty_decay(*env, addr.type_id)];
            if ((at.kind != TY_PTR && (!ty_is_int(at) || at.size != 8)) || !cur.match(TK_RPAREN))
                return false;
            if (cur.match(TK_COLON) && cur.pos < cur.end) {
                char cl[16];
                unsigned cn = decode(cl, sizeof(cl));
                if (!dev_streq_cstr(cl, cn, "memory")) return false;
            }
            if (cur.pos != cur.end) return false;
            unsigned id = alloc_ex_site(8); // 2: is 2 instructions after 1:
            if (!id) return false;
            a.mov_rr64(RCX, RAX); // x3 = addr
            a.asm_barrier();
            a.a64_system(ex.insn_word, id, 1); // 1: dc/ic/sys ..., x3
            a.a64_system(0x52800008u);         // mov w8, #0
            a.asm_barrier();
            a.mov_rm64(RCX, RBP, res_slot);
            emit_store(res_lv.type_id, RCX, 0, res_lv.addr_space);
            if (res_beg + 1 == res_end && cur.kinds[res_beg] == TK_IDENT) {
                int lid = find_local(cur.vals[res_beg], cur.src + cur.offs[res_beg], cur.lens[res_beg]);
                if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
            }
            ++const_memo_epoch;
            return true;
        }
        if (ex.kind == A64ExtableAsm::LoadZeroPad) {
            if (is_goto) return false;
            if (!cur.match(TK_COLON) || decode(oc, sizeof(oc)) != 3 ||
                !dev_streq_cstr(oc, 3, "=&r") || !cur.match(TK_LPAREN)) return false;
            ExprVal dst = gen_addr(depth + 1);
            const auto& dt = env->types[dst.type_id];
            if (!dst.is_lval || dst.bit_width || !ty_is_int(dt) || dt.size != 8 ||
                !cur.match(TK_RPAREN) || !cur.match(TK_COLON)) return false;
            int32_t dst_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, dst_slot, RAX);
            if (decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' || !cur.match(TK_LPAREN)) return false;
            ExprVal addr = gen_assign(depth + 1);
            const auto& at = env->types[ty_decay(*env, addr.type_id)];
            if ((at.kind != TY_PTR && (!ty_is_int(at) || at.size != 8)) ||
                !cur.match(TK_RPAREN) || !cur.match(TK_COMMA)) return false;
            // Second input is `"Q" (*(unsigned long *)addr)` — same address, skip balanced expr.
            unsigned qn = decode(ic, sizeof(ic));
            if (!dev_streq_cstr(ic, qn, "Q") || !cur.match(TK_LPAREN)) return false;
            unsigned level = 1;
            while (level && cur.pos < cur.end) {
                if (cur.kind() == TK_LPAREN) ++level;
                if (cur.kind() == TK_RPAREN) --level;
                ++cur.pos;
            }
            if (level) return false;
            if (cur.match(TK_COLON) && cur.pos < cur.end) {
                char cl[16];
                unsigned cn = decode(cl, sizeof(cl));
                if (!dev_streq_cstr(cl, cn, "memory")) return false;
            }
            if (cur.pos != cur.end) return false;
            unsigned id = alloc_ex_site();
            if (!id) return false;
            a.mov_rr64(RCX, RAX); // x3 = addr
            a.asm_barrier();
            a.a64_system(ex.insn_word, id, 1);
            a.asm_barrier();
            a.mov_rm64(RCX, RBP, dst_slot);
            emit_store(dst.type_id, RCX, 0, dst.addr_space);
            ++const_memo_epoch;
            return true;
        }
        if (ex.kind == A64ExtableAsm::FixedInstErr) {
            if (is_goto) return false;
            if (!cur.match(TK_COLON) || decode(oc, sizeof(oc)) != 2 ||
                oc[0] != '+' || oc[1] != 'r' || !cur.match(TK_LPAREN)) return false;
            unsigned err_beg = cur.pos;
            ExprVal err_lv = gen_addr(depth + 1);
            unsigned err_end = cur.pos;
            const auto& et = env->types[err_lv.type_id];
            if (!err_lv.is_lval || err_lv.bit_width || !ty_is_int(et) || et.size != 4 ||
                !cur.match(TK_RPAREN) || !cur.match(TK_COLON)) return false;
            int32_t err_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, err_slot, RAX);
            const uint8_t regs[] = {RDI, RSI, RDX, RCX, R8, R9, 16, 17};
            int in_ids[8];
            unsigned n_in = 0, in_mask = 0;
            if (cur.pos < cur.end && cur.kind() != TK_COLON) {
                do {
                    if (n_in >= 8) return false;
                    unsigned cn = decode(ic, sizeof(ic));
                    if ((!dev_streq_cstr(ic, cn, "r") && !dev_streq_cstr(ic, cn, "rZ")) ||
                        !cur.match(TK_LPAREN) || cur.kind() != TK_IDENT) return false;
                    int id = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                    ++cur.pos;
                    if (id < 0 || !cur.match(TK_RPAREN)) return false;
                    const LocalVar& lv = sc->locals[id];
                    const TypeRec& lt = env->types[lv.type_id];
                    unsigned reg = (unsigned)lv.known_sym_id;
                    if (lv.kind || lv.known_kind != 5 || reg > 7 || (in_mask & (1u << reg)) ||
                        (!ty_is_int(lt) && lt.kind != TY_PTR) || (lt.size != 4 && lt.size != 8)) return false;
                    in_mask |= (1u << reg);
                    in_ids[n_in++] = id;
                } while (cur.match(TK_COMMA));
            }
            if (cur.match(TK_COLON) && cur.pos < cur.end) {
                do {
                    char cl[16];
                    unsigned cn = decode(cl, sizeof(cl));
                    if (!dev_streq_cstr(cl, cn, "memory") && !dev_streq_cstr(cl, cn, "cc")) return false;
                } while (cur.match(TK_COMMA));
            }
            if (cur.pos != cur.end) return false;
            unsigned id = alloc_ex_site();
            if (!id) return false;
            a.asm_barrier();
            for (unsigned ii = 0; ii < n_in; ++ii) {
                const LocalVar& lv = sc->locals[in_ids[ii]];
                unsigned reg = (unsigned)lv.known_sym_id;
                if (env->types[lv.type_id].size == 4) a.mov_rm32(regs[reg], RBP, lv.rbp_off);
                else a.mov_rm64(regs[reg], RBP, lv.rbp_off);
            }
            // Load err into w8 (RAX) without clobbering x0..x7: read &err into x10, load *x10 into w8.
            a.mov_rm64(R10, RBP, err_slot);
            emit_load(err_lv.type_id, R10, 0, err_lv.addr_space);
            a.a64_system(ex.insn_word, id, 1);
            a.asm_barrier();
            a.mov_rm64(RCX, RBP, err_slot);
            emit_store(err_lv.type_id, RCX, 0, err_lv.addr_space);
            if (err_beg + 1 == err_end && cur.kinds[err_beg] == TK_IDENT) {
                int lid = find_local(cur.vals[err_beg], cur.src + cur.offs[err_beg], cur.lens[err_beg]);
                if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
            }
            ++const_memo_epoch;
            return true;
        }

        if (!is_goto || num_gotos >= FC_MAX_GOTOS) return false;

        if (ex.kind == A64ExtableAsm::GetMem) {
            if (!cur.match(TK_COLON) || decode(oc, sizeof(oc)) != 2 ||
                oc[0] != '=' || oc[1] != 'r' || !cur.match(TK_LPAREN)) return false;
            unsigned dst_beg = cur.pos;
            ExprVal dst = gen_addr(depth + 1);
            unsigned dst_end = cur.pos;
            const auto& dt = env->types[dst.type_id];
            if (!dst.is_lval || dst.bit_width || !ty_is_int(dt) ||
                (dt.size != 8 && dt.size != ex.width) || !cur.match(TK_RPAREN) || !cur.match(TK_COLON))
                return false;
            // Store &dst in a frame slot (NOT on the x15 shadow stack!) so an
            // exception jump to `label` never leaks shadow stack space.
            int32_t dst_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, dst_slot, RAX);
            if (decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' || !cur.match(TK_LPAREN)) return false;
            ExprVal addr = gen_assign(depth + 1);
            const auto& at = env->types[ty_decay(*env, addr.type_id)];
            if ((at.kind != TY_PTR && (!ty_is_int(at) || at.size != 8)) || !cur.match(TK_RPAREN)) return false;
            if (!cur.match(TK_COLON)) return false;
            if (cur.pos < cur.end && cur.kind() != TK_COLON) {
                char cl[16];
                unsigned cn = decode(cl, sizeof(cl));
                if (!dev_streq_cstr(cl, cn, "memory")) return false;
            }
            if (!cur.match(TK_COLON) || cur.kind() != TK_IDENT || cur.pos + 1 != cur.end) return false;
            unsigned id = alloc_ex_site();
            if (!id) return false;
            a.mov_rr64(RCX, RAX); // x3 = addr
            a.asm_barrier();
            unsigned jp = a.a64_jump_label(false, id);
            sc->gotos[num_gotos++] = {cur.tok_val(), tag_cur_off(cur.tok_off()),
                                      cur.tok_len(), jp, cur_inline_id};
            a.asm_barrier();
            a.mov_rm64(RCX, RBP, dst_slot);
            emit_store(dst.type_id, RCX, 0, dst.addr_space);
            if (dst_end == dst_beg + 1 && cur.kinds[dst_beg] == TK_IDENT) {
                cur.pos = dst_beg;
                int lid = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
            }
            ++const_memo_epoch;
            return true;
        }

        if (ex.kind == A64ExtableAsm::PutMem) {
            if (!cur.match(TK_COLON) || !cur.match(TK_COLON)) return false;
            unsigned n1 = decode(ic, sizeof(ic));
            if (!(dev_streq_cstr(ic, n1, "rZ") || dev_streq_cstr(ic, n1, "r")) ||
                !cur.match(TK_LPAREN)) return false;
            ExprVal val = gen_assign(depth + 1);
            const auto& vt = env->types[val.type_id];
            if ((!ty_is_int(vt) && vt.kind != TY_PTR) || !cur.match(TK_RPAREN) || !cur.match(TK_COMMA))
                return false;
            int32_t val_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, val_slot, RAX);
            if (decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' || !cur.match(TK_LPAREN)) return false;
            ExprVal addr = gen_assign(depth + 1);
            const auto& at = env->types[ty_decay(*env, addr.type_id)];
            if ((at.kind != TY_PTR && (!ty_is_int(at) || at.size != 8)) || !cur.match(TK_RPAREN)) return false;
            if (!cur.match(TK_COLON)) return false;
            if (cur.pos < cur.end && cur.kind() != TK_COLON) {
                char cl[16];
                unsigned cn = decode(cl, sizeof(cl));
                if (!dev_streq_cstr(cl, cn, "memory")) return false;
            }
            if (!cur.match(TK_COLON) || cur.kind() != TK_IDENT || cur.pos + 1 != cur.end) return false;
            unsigned id = alloc_ex_site();
            if (!id) return false;
            a.mov_rr64(RCX, RAX);          // x3 = addr
            a.mov_rm64(RAX, RBP, val_slot); // x8 = val
            a.asm_barrier();
            unsigned jp = a.a64_jump_label(false, id);
            sc->gotos[num_gotos++] = {cur.tok_val(), tag_cur_off(cur.tok_off()),
                                      cur.tok_len(), jp, cur_inline_id};
            a.asm_barrier();
            ++const_memo_epoch;
            return true;
        }
        return false;
    }

    // Linux arm64 per-CPU critical section ops (arch/arm64/include/asm/percpu.h).
    template<class Decoder>
    __device__ __noinline__ bool gen_a64_percpu(const char* text, unsigned len, int depth, Decoder& decode) {
        A64PercpuAsm pc{};
        unsigned count = 0;
        for (unsigned group = 0; group < 2; ++group) {
            if (!cur.match(TK_COLON)) return false;
            do {
                if (count == 8) return false;
                auto& arg = pc.args[count];
                arg.name = nullptr; arg.len = 0;
                if (cur.match(TK_LBRACK)) {
                    if (cur.kind() != TK_IDENT) return false;
                    arg.name = cur.tok_str();
                    arg.len = cur.tok_len();
                    ++cur.pos;
                    if (!cur.match(TK_RBRACK)) return false;
                }
                arg.size = decode(arg.constraint, sizeof(arg.constraint));
                if (!arg.size || !cur.match(TK_LPAREN)) return false;
                arg.begin = cur.pos;
                unsigned level = 1;
                while (level && cur.pos < cur.end) {
                    if (cur.kind() == TK_LPAREN) ++level;
                    if (cur.kind() == TK_RPAREN) --level;
                    ++cur.pos;
                }
                arg.end = cur.pos - 1;
                if (level || arg.begin >= arg.end) return false;
                ++count;
            } while (cur.match(TK_COMMA));
            if (group == 0) pc.outputs = count;
        }
        pc.inputs = count - pc.outputs;
        if (!cur.match(TK_COLON)) return false;
        bool has_mem = false;
        do {
            char cl[16];
            unsigned cn = decode(cl, sizeof(cl));
            if (dev_streq_cstr(cl, cn, "memory")) has_mem = true;
            else if (!dev_streq_cstr(cl, cn, "cc")) return false;
        } while (cur.match(TK_COMMA));
        if (!has_mem || cur.pos != cur.end || !pc.parse(text, len)) return false;

        auto alloc_alt = [&](uint32_t cap, unsigned nw, const uint32_t* words) -> unsigned {
            unsigned base = tu_alloc_asm_text(*env, sizeof(A64JumpSite) + 3);
            if (base == UINT32_MAX) return 0;
            unsigned id = ((base + 3) & ~3u) + 1;
            A64JumpSite site{};
            site.key = UINT32_MAX;
            site.pc = UINT32_MAX;
            site.target = UINT32_MAX;
            site.capability = 0x10000u | cap;
            site.alt_pc = UINT32_MAX;
            site.orig_len = (uint8_t)(nw * 4u);
            site.alt_len = (uint8_t)(nw * 4u);
            for (unsigned k = 0; k < nw; ++k) site.alt_words[k] = words[k];
            a64_jump_site(*env, id) = site;
            return id;
        };
        auto eval_gprs = [&]() -> bool {
            cur.pos = pc.args[0].begin; cur.end = pc.args[0].end;
            ExprVal gv;
            if (cur.match(TK_STAR)) {
                ExprVal ptr = gen_unary(depth + 1);
                const auto& t = env->types[ty_decay(*env, ptr.type_id)];
                if (t.kind != TY_PTR) return false;
                gv = {t.base, true, 0, 0, env->types[t.base].addr_space};
            } else gv = gen_addr(depth + 1);
            return cur.pos == cur.end && !err_code && gv.is_lval && env->types[gv.type_id].size == 2;
        };
        auto invalidate_local = [&](unsigned idx) {
            const auto& arg = pc.args[idx];
            if (arg.end == arg.begin + 1 && cur.kinds[arg.begin] == TK_IDENT) {
                cur.pos = arg.begin;
                int lid = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
            }
        };

        uint32_t mrs_el2 = 0xd53cd04au; // mrs x10, tpidr_el2
        unsigned id_vhe = alloc_alt(pc.cap_vhe, 1, &mrs_el2);
        if (!id_vhe) return false;

        if (pc.kind == A64PercpuAsm::Read) {
            cur.pos = pc.args[2].begin; cur.end = pc.args[2].end;
            ExprVal dst = gen_addr(depth + 1);
            if (cur.pos != cur.end || err_code || !dst.is_lval || !ty_is_int(env->types[dst.type_id])) return false;
            a.push(RAX); // &val
            if (!eval_gprs()) return false;
            a.push(RAX); // &(*gprs)
            cur.pos = pc.args[3].begin; cur.end = pc.args[3].end;
            ExprVal pcp = gen_assign(depth + 1);
            if (cur.pos != cur.end || err_code) return false;
            unsigned size = pc.width == 8 ? 3u : pc.width == 4 ? 2u : pc.width == 2 ? 1u : 0u;
            a.a64_system(0xaa0803e9u);             // mov x9, x8 (pcp)
            a.pop(RCX);                            // x3 = gprs
            a.asm_barrier();
            a.a64_system(0x528fa92au);             // mov w10, #0x7d49 (pcp=9,off=10,addr=31)
            a.a64_system(0x7900006au);             // strh w10, [x3]
            a.a64_system(0xd538d08au, id_vhe, 1);  // mrs x10, tpidr_el1 / el2
            a.a64_system((size << 30) | 0x386a6928u); // ldr[b|h] w8/x8, [x9, x10]
            a.a64_system(0x7900007fu);             // strh wzr, [x3]
            a.asm_barrier();
            a.pop(RCX);                            // x3 = &val
            emit_store(dst.type_id, RCX, 0, dst.addr_space);
            invalidate_local(2);
            ++const_memo_epoch;
            return true;
        }
        if (pc.kind == A64PercpuAsm::Write) {
            if (!eval_gprs()) return false;
            a.push(RAX); // &(*gprs)
            cur.pos = pc.args[2].begin; cur.end = pc.args[2].end;
            ExprVal pcp = gen_assign(depth + 1);
            if (cur.pos != cur.end || err_code) return false;
            a.push(RAX); // pcp
            cur.pos = pc.args[3].begin; cur.end = pc.args[3].end;
            ExprVal val = gen_assign(depth + 1);
            if (cur.pos != cur.end || err_code) return false;
            unsigned size = pc.width == 8 ? 3u : pc.width == 4 ? 2u : pc.width == 2 ? 1u : 0u;
            a.pop(R10);
            a.a64_system(0xaa0a03e9u);             // mov x9, x10 (pcp)
            a.pop(RCX);                            // x3 = gprs
            a.asm_barrier();
            a.a64_system(0x528fa92au);             // mov w10, #0x7d49
            a.a64_system(0x7900006au);             // strh w10, [x3]
            a.a64_system(0xd538d08au, id_vhe, 1);  // mrs x10, tpidr_el1 / el2
            a.a64_system((size << 30) | 0x382a6928u); // str[b|h] w8/x8, [x9, x10]
            a.a64_system(0x7900007fu);             // strh wzr, [x3]
            a.asm_barrier();
            ++const_memo_epoch;
            return true;
        }

        unsigned id_lse = alloc_alt(pc.cap_lse, pc.n_words, pc.alt_words);
        if (!id_lse) return false;

        if (pc.kind == A64PercpuAsm::Cmpxchg) {
            cur.pos = pc.args[4].begin; cur.end = pc.args[4].end;
            ExprVal dst = gen_addr(depth + 1);
            if (cur.pos != cur.end || err_code || !dst.is_lval || !ty_is_int(env->types[dst.type_id])) return false;
            a.push(RAX); // &oldval
            if (!eval_gprs()) return false;
            a.push(RAX); // gprs
            cur.pos = pc.args[5].begin; cur.end = pc.args[5].end;
            gen_assign(depth + 1);
            if (cur.pos != cur.end || err_code) return false;
            a.push(RAX); // pcp
            cur.pos = pc.args[7].begin; cur.end = pc.args[7].end;
            gen_assign(depth + 1);
            if (cur.pos != cur.end || err_code) return false;
            a.push(RAX); // new
            cur.pos = pc.args[6].begin; cur.end = pc.args[6].end;
            gen_assign(depth + 1); // x8 = old
            if (cur.pos != cur.end || err_code) return false;
            a.pop(R10); a.a64_system(0xaa0a03edu); // mov x13, x10 (new)
            a.pop(R10); a.a64_system(0xaa0a03e9u); // mov x9, x10 (pcp)
            a.pop(RCX);                            // x3 = gprs
            a.asm_barrier();
            a.a64_system(0x5285a92au);             // mov w10, #0x2d49 (pcp=9,off=10,addr=11)
            a.a64_system(0x7900006au);             // strh w10, [x3]
            a.a64_system(0xd538d08au, id_vhe, 1);  // mrs x10, tpidr_el1 / el2
            a.a64_system(0x8b0a012bu);             // add x11, x9, x10
            a.a64_system(pc.orig_words[0], id_lse, 1);
            for (unsigned k = 1; k < pc.n_words; ++k) a.a64_system(pc.orig_words[k]);
            a.a64_system(0x7900007fu);             // strh wzr, [x3]
            a.a64_system(0xaa0e03e8u);             // mov x8, x14 (oldval)
            a.asm_barrier();
            a.pop(RCX);                            // x3 = &oldval
            emit_store(dst.type_id, RCX, 0, dst.addr_space);
            invalidate_local(4);
            ++const_memo_epoch;
            return true;
        }

        // Op, AddRet, Xchg
        bool returns = (pc.kind == A64PercpuAsm::AddRet || pc.kind == A64PercpuAsm::Xchg);
        ExprVal dst{};
        if (returns) {
            cur.pos = pc.args[4].begin; cur.end = pc.args[4].end;
            dst = gen_addr(depth + 1);
            if (cur.pos != cur.end || err_code || !dst.is_lval || !ty_is_int(env->types[dst.type_id])) return false;
            a.push(RAX); // &ret
        }
        if (!eval_gprs()) return false;
        a.push(RAX); // gprs
        cur.pos = pc.args[5].begin; cur.end = pc.args[5].end;
        gen_assign(depth + 1);
        if (cur.pos != cur.end || err_code) return false;
        a.push(RAX); // pcp
        cur.pos = pc.args[6].begin; cur.end = pc.args[6].end;
        gen_assign(depth + 1); // x8 = val
        if (cur.pos != cur.end || err_code) return false;
        a.pop(R10); a.a64_system(0xaa0a03e9u); // mov x9, x10 (pcp)
        a.pop(RCX);                            // x3 = gprs
        a.asm_barrier();
        a.a64_system(0x5285a92au);             // mov w10, #0x2d49 (pcp=9,off=10,addr=11)
        a.a64_system(0x7900006au);             // strh w10, [x3]
        a.a64_system(0xd538d08au, id_vhe, 1);  // mrs x10, tpidr_el1 / el2
        a.a64_system(0x8b0a012bu);             // add x11, x9, x10
        a.a64_system(pc.orig_words[0], id_lse, 1);
        for (unsigned k = 1; k < pc.n_words; ++k) a.a64_system(pc.orig_words[k]);
        a.a64_system(0x7900007fu);             // strh wzr, [x3]
        if (returns) a.a64_system(0xaa0d03e8u); // mov x8, x13 (ret)
        a.asm_barrier();
        if (returns) {
            a.pop(RCX);                        // x3 = &ret
            emit_store(dst.type_id, RCX, 0, dst.addr_space);
            invalidate_local(4);
        }
        ++const_memo_epoch;
        return true;
    }

    template<class Decoder>
    __device__ __noinline__ bool gen_a64_cmpwait(const char* text, unsigned len, int depth, Decoder& decode) {
        A64CmpwaitAsm cw{};
        unsigned count = 0;
        for (unsigned group = 0; group < 2; ++group) {
            if (!cur.match(TK_COLON)) return false;
            do {
                if (count == 3) return false;
                auto& arg = cw.args[count];
                arg.name = nullptr; arg.len = 0;
                if (cur.match(TK_LBRACK)) {
                    if (cur.kind() != TK_IDENT) return false;
                    arg.name = cur.tok_str(); arg.len = cur.tok_len();
                    ++cur.pos;
                    if (!cur.match(TK_RBRACK)) return false;
                }
                arg.size = decode(arg.constraint, sizeof(arg.constraint));
                if (!arg.size || !cur.match(TK_LPAREN)) return false;
                arg.begin = cur.pos;
                unsigned level = 1;
                while (level && cur.pos < cur.end) {
                    if (cur.kind() == TK_LPAREN) ++level;
                    if (cur.kind() == TK_RPAREN) --level;
                    ++cur.pos;
                }
                arg.end = cur.pos - 1;
                if (level || arg.begin >= arg.end) return false;
                ++count;
            } while (cur.match(TK_COMMA));
        }
        if (count != 3) return false;
        if (cur.match(TK_COLON) && cur.pos < cur.end) {
            char cl[16];
            unsigned cn = decode(cl, sizeof(cl));
            if (!dev_streq_cstr(cl, cn, "memory")) return false;
        }
        if (cur.pos != cur.end || !cw.parse(text, len)) return false;
        cur.pos = cw.args[1].begin; cur.end = cw.args[1].end;
        ExprVal mv;
        if (cur.match(TK_STAR)) {
            ExprVal ptr = gen_unary(depth + 1);
            const auto& pt = env->types[ty_decay(*env, ptr.type_id)];
            if (pt.kind != TY_PTR) { err_code = -102; return true; }
            mv = {pt.base, true, 0, 0, env->types[pt.base].addr_space};
        } else mv = gen_addr(depth + 1);
        const auto& mt = env->types[mv.type_id];
        if (cur.pos != cur.end || err_code || !mv.is_lval || !ty_is_int(mt) || mt.size != cw.width) {
            err_code = -102;
            return true;
        }
        a.push(RAX); // &v
        cur.pos = cw.args[2].begin; cur.end = cw.args[2].end;
        ExprVal vv = gen_assign(depth + 1);
        if (cur.pos != cur.end || err_code || !ty_is_int(env->types[vv.type_id])) {
            err_code = -102;
            return true;
        }
        a.pop(RCX); // x3 = &v
        a.asm_barrier();
        cw.assemble(a);
        a.asm_barrier();
        ++const_memo_epoch;
        return true;
    }

    // Linux arm64 runtime_const_{ptr,shift_right_32,mask_32} (arch/arm64/include/asm/runtime-const.h).
    template<class Decoder>
    __device__ __noinline__ bool gen_a64_runtime_const(const char* text, unsigned len, int depth, Decoder& decode) {
        unsigned p = 0;
        auto hsp = [&]() { while (p < len && (text[p] == ' ' || text[p] == '\t')) ++p; };
        auto take = [&](const char* s) {
            hsp();
            unsigned j = p;
            while (*s) if (j >= len || text[j++] != *s++) return false;
            p = j; return true;
        };
        auto eol = [&]() { hsp(); if (p < len && text[p] == '\n') { ++p; return true; } return false; };

        if (!take("1:")) return false;
        unsigned kind = 0; // 1=ptr (4 insns), 2=shift (1 insn), 3=mask (1 insn)
        if (take("movz") && take("%0") && take(",") && take("#0xcdef") && eol() &&
            take("movk") && take("%0") && take(",") && take("#0x89ab") && take(",") && take("lsl") && take("#16") && eol() &&
            take("movk") && take("%0") && take(",") && take("#0x4567") && take(",") && take("lsl") && take("#32") && eol() &&
            take("movk") && take("%0") && take(",") && take("#0x0123") && take(",") && take("lsl") && take("#48") && eol()) {
            kind = 1;
        } else {
            p = 0; take("1:");
            if (take("lsr") && take("%w0") && take(",") && take("%w1") && take(",") && take("#12") && eol()) {
                kind = 2;
            } else {
                p = 0; take("1:");
                if (take("ubfx") && take("%w0") && take(",") && take("%w1") && take(",") &&
                    take("#0") && take(",") && take("#32") && eol()) {
                    kind = 3;
                } else return false;
            }
        }
        if (!take(".pushsection")) return false;
        hsp();
        unsigned ss = p;
        while (p < len && (is_ident_cont_ch((unsigned char)text[p]) || text[p] == '.' || text[p] == '_')) ++p;
        unsigned sn = p - ss;
        const char* want_pfx = (kind == 1) ? "runtime_ptr_" : (kind == 2) ? "runtime_shift_" : "runtime_mask_";
        unsigned pfx_n = (kind == 1) ? 12u : (kind == 2) ? 14u : 13u;
        if (sn <= pfx_n || !dev_streq(text + ss, pfx_n, want_pfx, pfx_n)) return false;
        if (!take(",") || !take("\"a\"") || !eol() ||
            !take(".long") || !take("1b") || !take("-") || !take(".") || !eol() ||
            !take(".popsection")) return false;
        while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
        if (p != len) return false;

        char oc[8], ic[8];
        if (!cur.match(TK_COLON) || decode(oc, sizeof(oc)) != 2 || oc[0] != '=' || oc[1] != 'r' ||
            !cur.match(TK_LPAREN)) return false;
        unsigned dst_beg = cur.pos;
        ExprVal dst = gen_addr(depth + 1);
        unsigned dst_end = cur.pos;
        const TypeRec& dt = env->types[dst.type_id];
        if (!dst.is_lval || dst.bit_width || (!ty_is_int(dt) && dt.kind != TY_PTR) ||
            dt.size != 8 || !cur.match(TK_RPAREN)) return false;
        int32_t dst_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, dst_slot, RAX);
        if (kind != 1) {
            if (!cur.match(TK_COLON) || decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' ||
                !cur.match(TK_LPAREN)) return false;
            ExprVal val = gen_assign(depth + 1);
            const TypeRec& vt = env->types[ty_decay(*env, val.type_id)];
            if (!ty_is_int(vt) || !cur.match(TK_RPAREN)) return false;
        }
        if (cur.pos != cur.end) return false;

        // Store the runtime_* section name in asm_text (never rewound by
        // k_a64_canonicalize_tu_after_parse, unlike synth_names).
        uint32_t name_off = tu_alloc_asm_text(*env, sn + 1u);
        if (name_off == UINT32_MAX) return false;
        for (unsigned i = 0; i < sn; ++i) env->asm_text[name_off + i] = text[ss + i];
        env->asm_text[name_off + sn] = '\0';
        unsigned base = tu_alloc_asm_text(*env, sizeof(A64JumpSite) + 3);
        if (base == UINT32_MAX) return false;
        unsigned id = ((base + 3) & ~3u) + 1;
        A64JumpSite site{};
        site.key = name_off;
        site.addend = sn;
        site.pc = UINT32_MAX;
        site.target = UINT32_MAX;
        site.capability = 0x100000u;
        site.alt_pc = UINT32_MAX;
        site.orig_len = (kind == 1) ? 16 : 4;
        site.alt_len = 0;
        a64_jump_site(*env, id) = site;

        a.asm_barrier();
        if (kind == 1) {
            a.a64_system(0xd299bde8u, id, 1); // 1: movz x8, #0xcdef
            a.a64_system(0xf2b13568u);        // movk x8, #0x89ab, lsl #16
            a.a64_system(0xf2c8ace8u);        // movk x8, #0x4567, lsl #32
            a.a64_system(0xf2e02468u);        // movk x8, #0x0123, lsl #48
        } else if (kind == 2) {
            a.a64_system(0x530c7d08u, id, 1); // 1: lsr w8, w8, #12
        } else {
            a.a64_system(0x53007d08u, id, 1); // 1: ubfx w8, w8, #0, #32 (lsr w8, w8, #0)
        }
        a.asm_barrier();
        a.mov_rm64(RCX, RBP, dst_slot);
        emit_store(dst.type_id, RCX, 0, dst.addr_space);
        if (dst_beg + 1 == dst_end && cur.kinds[dst_beg] == TK_IDENT) {
            int lid = find_local(cur.vals[dst_beg], cur.src + cur.offs[dst_beg], cur.lens[dst_beg]);
            if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
        }
        ++const_memo_epoch;
        return true;
    }

    // Linux arm64 __ll_sc_atomic64_dec_if_positive (arch/arm64/include/asm/atomic_ll_sc.h).
    template<class Decoder>
    __device__ __noinline__ bool gen_a64_dec_if_pos64(const char* text, unsigned len, int depth, Decoder& decode) {
        A64DecIfPos64Asm dec{};
        if (!cur.match(TK_COLON)) return false;
        unsigned count = 0;
        do {
            if (count >= 3) return false;
            auto& arg = dec.args[count];
            arg.name = nullptr; arg.len = 0;
            arg.size = decode(arg.constraint, sizeof(arg.constraint));
            if (!arg.size || !cur.match(TK_LPAREN)) return false;
            arg.begin = cur.pos;
            unsigned level = 1;
            while (level && cur.pos < cur.end) {
                if (cur.kind() == TK_LPAREN) ++level;
                if (cur.kind() == TK_RPAREN) --level;
                ++cur.pos;
            }
            arg.end = cur.pos - 1;
            if (level || arg.begin >= arg.end) return false;
            ++count;
        } while (cur.match(TK_COMMA));
        if (count != 3) return false;
        if (!cur.match(TK_COLON) || (cur.pos < cur.end && cur.kind() != TK_COLON)) return false;
        bool cc = false, mem = false;
        if (cur.match(TK_COLON) && cur.pos < cur.end) {
            do {
                char cl[16];
                unsigned cn = decode(cl, sizeof(cl));
                if (dev_streq_cstr(cl, cn, "cc")) cc = true;
                else if (dev_streq_cstr(cl, cn, "memory")) mem = true;
                else return false;
            } while (cur.match(TK_COMMA));
        }
        if (cur.pos != cur.end || !cc || !mem || !dec.parse(text, len)) return false;

        auto eval_out = [&](const A64ExclusiveAsm::Operand& op, ExprVal& out_v) -> bool {
            cur.pos = op.begin; cur.end = op.end;
            out_v = gen_addr(depth + 1);
            const auto& ot = env->types[out_v.type_id];
            return cur.pos == cur.end && !err_code && out_v.is_lval && !out_v.bit_width &&
                   ty_is_int(ot) && ot.size == 8;
        };
        ExprVal res_v{}, tmp_v{}, mem_v{};
        if (!eval_out(dec.args[0], res_v)) return false;
        int32_t res_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, res_slot, RAX);
        if (!eval_out(dec.args[1], tmp_v)) return false;
        int32_t tmp_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, tmp_slot, RAX);
        cur.pos = dec.args[2].begin; cur.end = dec.args[2].end;
        mem_v = gen_addr(depth + 1);
        const auto& mt = env->types[mem_v.type_id];
        if (cur.pos != cur.end || err_code || !mem_v.is_lval || mem_v.bit_width ||
            !ty_is_int(mt) || mt.size != 8) return false;
        a.mov_rr64(RCX, RAX); // x3 = &v->counter
        a.asm_barrier();
        dec.assemble(a);
        a.a64_system(0xaa0903eau); // mov x10, x9 (preserve tmp across store)
        a.asm_barrier();
        a.mov_rm64(RCX, RBP, res_slot);
        emit_store(res_v.type_id, RCX, 0, res_v.addr_space);
        a.mov_rr64(RAX, R10);
        a.mov_rm64(RCX, RBP, tmp_slot);
        emit_store(tmp_v.type_id, RCX, 0, tmp_v.addr_space);
        for (unsigned oi = 0; oi < 2; ++oi) {
            if (dec.args[oi].begin + 1 == dec.args[oi].end && cur.kinds[dec.args[oi].begin] == TK_IDENT) {
                int lid = find_local(cur.vals[dec.args[oi].begin], cur.src + cur.offs[dec.args[oi].begin], cur.lens[dec.args[oi].begin]);
                if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
            }
        }
        ++const_memo_epoch;
        return true;
    }

    // Linux arm64 __ll_sc__cmpxchg128[_mb] (arch/arm64/include/asm/atomic_ll_sc.h).
    template<class Decoder>
    __device__ __noinline__ bool gen_a64_cmpxchg128(const char* text, unsigned len, int depth, Decoder& decode) {
        A64Cmpxchg128Asm cx{};
        unsigned count = 0;
        for (unsigned group = 0; group < 2; ++group) {
            if (!cur.match(TK_COLON)) return false;
            do {
                if (count >= 8) return false;
                auto& arg = cx.args[count];
                arg.name = nullptr; arg.len = 0;
                if (cur.match(TK_LBRACK)) {
                    if (cur.kind() != TK_IDENT) return false;
                    arg.name = cur.tok_str(); arg.len = cur.tok_len();
                    ++cur.pos;
                    if (!cur.match(TK_RBRACK)) return false;
                }
                arg.size = decode(arg.constraint, sizeof(arg.constraint));
                if (!arg.size || !cur.match(TK_LPAREN)) return false;
                arg.begin = cur.pos;
                unsigned level = 1;
                while (level && cur.pos < cur.end) {
                    if (cur.kind() == TK_LPAREN) ++level;
                    if (cur.kind() == TK_RPAREN) --level;
                    ++cur.pos;
                }
                arg.end = cur.pos - 1;
                if (level || arg.begin >= arg.end) return false;
                ++count;
            } while (cur.match(TK_COMMA));
            if (group == 0 && count != 4) return false;
        }
        if (count != 8) return false;
        bool cc = false, mem = false;
        if (cur.match(TK_COLON) && cur.pos < cur.end) {
            do {
                char cl[16];
                unsigned cn = decode(cl, sizeof(cl));
                if (dev_streq_cstr(cl, cn, "cc")) cc = true;
                else if (dev_streq_cstr(cl, cn, "memory")) mem = true;
                else return false;
            } while (cur.match(TK_COMMA));
        }
        if (cur.pos != cur.end || !cc || !cx.parse(text, len, mem)) return false;

        cur.pos = cx.args[0].begin; cur.end = cx.args[0].end;
        ExprVal mv;
        if (cur.match(TK_STAR)) {
            ExprVal ptr = gen_unary(depth + 1);
            const auto& pt = env->types[ty_decay(*env, ptr.type_id)];
            if (pt.kind != TY_PTR) return false;
            mv = {pt.base, true, 0, 0, env->types[pt.base].addr_space};
        } else mv = gen_addr(depth + 1);
        if (cur.pos != cur.end || err_code || !mv.is_lval || mv.bit_width || env->types[mv.type_id].size != 16)
            return false;
        int32_t v_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, v_slot, RAX);

        ExprVal out_v[3];
        int32_t out_slot[3];
        for (unsigned i = 0; i < 3; ++i) {
            cur.pos = cx.args[1 + i].begin; cur.end = cx.args[1 + i].end;
            out_v[i] = gen_addr(depth + 1);
            const auto& ot = env->types[out_v[i].type_id];
            if (cur.pos != cur.end || err_code || !out_v[i].is_lval || out_v[i].bit_width ||
                !ty_is_int(ot) || (i < 2 ? ot.size != 8 : (ot.size != 4 && ot.size != 8)))
                return false;
            out_slot[i] = alloc_stack(8, 8);
            a.mov_mr64(RBP, out_slot[i], RAX);
        }
        int32_t in_slot[4];
        for (unsigned i = 0; i < 4; ++i) {
            cur.pos = cx.args[4 + i].begin; cur.end = cx.args[4 + i].end;
            ExprVal iv = gen_assign(depth + 1);
            const auto& it = env->types[ty_decay(*env, iv.type_id)];
            if (cur.pos != cur.end || err_code || !ty_is_int(it) || it.size != 8) return false;
            in_slot[i] = alloc_stack(8, 8);
            a.mov_mr64(RBP, in_slot[i], RAX);
        }

        // Load in safe order: x14 (nh), x13 (nl), x12 (oh), x11 (ol), x3 (&v).
        // Aligned RBP loads only ever touch x12 (if disp > 255), so load x12 last among x12..x14,
        // and load x3/x11 before x12 so large disp on x3/x11 cannot clobber x12.
        a.asm_barrier();
        a.mov_rm64(RCX, RBP, v_slot);      // x3 = &v
        a.mov_rm64(R11, RBP, in_slot[0]);  // x11 = ol
        a.mov_rm64(RAX, RBP, in_slot[3]);  // x8 = nh
        a.a64_system(0xaa0803eeu);         // mov x14, x8
        a.mov_rm64(RAX, RBP, in_slot[2]);  // x8 = nl
        a.a64_system(0xaa0803edu);         // mov x13, x8
        a.mov_rm64(RAX, RBP, in_slot[1]);  // x8 = oh
        a.a64_system(0xaa0803ecu);         // mov x12, x8
        cx.assemble(a);                    // outputs: x8=rl, x9=rh, w10=tmp
        a.a64_system(0xaa0903ebu);         // mov x11, x9 (rh)
        a.asm_barrier();
        a.mov_rm64(RCX, RBP, out_slot[0]);
        emit_store(out_v[0].type_id, RCX, 0, out_v[0].addr_space);
        a.mov_rr64(RAX, R11);
        a.mov_rm64(RCX, RBP, out_slot[1]);
        emit_store(out_v[1].type_id, RCX, 0, out_v[1].addr_space);
        a.mov_rr32(RAX, R10);
        a.mov_rm64(RCX, RBP, out_slot[2]);
        emit_store(out_v[2].type_id, RCX, 0, out_v[2].addr_space);
        for (unsigned oi = 1; oi <= 3; ++oi) {
            if (cx.args[oi].begin + 1 == cx.args[oi].end && cur.kinds[cx.args[oi].begin] == TK_IDENT) {
                int lid = find_local(cur.vals[cx.args[oi].begin], cur.src + cur.offs[cx.args[oi].begin], cur.lens[cx.args[oi].begin]);
                if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
            }
        }
        ++const_memo_epoch;
        return true;
    }

    // Linux arm64 futex LL/SC and FEAT_LSUI templates (arch/arm64/include/asm/futex.h).
    template<class Decoder>
    __device__ __noinline__ bool gen_a64_futex(const char* text, unsigned len, int depth, Decoder& decode) {
        A64FutexAsm fx{};
        unsigned count = 0;
        for (unsigned group = 0; group < 2; ++group) {
            if (!cur.match(TK_COLON)) return false;
            do {
                if (count >= 8) return false;
                auto& arg = fx.args[count];
                arg.name = nullptr; arg.len = 0;
                if (cur.match(TK_LBRACK)) {
                    if (cur.kind() != TK_IDENT) return false;
                    arg.name = cur.tok_str(); arg.len = cur.tok_len();
                    ++cur.pos;
                    if (!cur.match(TK_RBRACK)) return false;
                }
                arg.size = decode(arg.constraint, sizeof(arg.constraint));
                if (!arg.size || !cur.match(TK_LPAREN)) return false;
                arg.begin = cur.pos;
                unsigned level = 1;
                while (level && cur.pos < cur.end) {
                    if (cur.kind() == TK_LPAREN) ++level;
                    if (cur.kind() == TK_RPAREN) --level;
                    ++cur.pos;
                }
                arg.end = cur.pos - 1;
                if (level || arg.begin >= arg.end) return false;
                ++count;
            } while (cur.match(TK_COMMA));
            if (group == 0) fx.outputs = count;
            else fx.inputs = count - fx.outputs;
        }
        if (!cur.match(TK_COLON)) return false;
        char cl[16];
        unsigned cln = decode(cl, sizeof(cl));
        if (!dev_streq_cstr(cl, cln, "memory") || cur.pos != cur.end) return false;
        if (!fx.parse(text, len)) return false;

        auto alloc_fx_ex = [&](uint16_t ex_type, uint8_t fixup_bytes) -> unsigned {
            unsigned base = tu_alloc_asm_text(*env, sizeof(A64JumpSite) + 3);
            if (base == UINT32_MAX) return 0;
            unsigned id = ((base + 3) & ~3u) + 1;
            A64JumpSite site{};
            site.key = UINT32_MAX;
            site.addend = (8u << 0) | (31u << 5); // err = w8, zero = wzr
            site.pc = UINT32_MAX;
            site.target = UINT32_MAX;
            site.capability = 0x40000u | ex_type;
            site.alt_pc = UINT32_MAX;
            site.orig_len = fixup_bytes;
            site.alt_len = 0;
            a64_jump_site(*env, id) = site;
            return id;
        };
        auto eval_mem = [&](const A64ExclusiveAsm::Operand& op, unsigned want_sz) -> bool {
            cur.pos = op.begin; cur.end = op.end;
            ExprVal mv;
            if (cur.match(TK_STAR)) {
                ExprVal ptr = gen_unary(depth + 1);
                const auto& pt = env->types[ty_decay(*env, ptr.type_id)];
                if (pt.kind != TY_PTR) return false;
                mv = {pt.base, true, 0, 0, env->types[pt.base].addr_space};
            } else mv = gen_addr(depth + 1);
            const auto& mt = env->types[mv.type_id];
            return cur.pos == cur.end && !err_code && mv.is_lval && !mv.bit_width &&
                   ty_is_int(mt) && mt.size == want_sz;
        };
        auto eval_lval = [&](const A64ExclusiveAsm::Operand& op, unsigned want_sz, ExprVal& ov) -> bool {
            cur.pos = op.begin; cur.end = op.end;
            ov = gen_addr(depth + 1);
            const auto& ot = env->types[ov.type_id];
            return cur.pos == cur.end && !err_code && ov.is_lval && !ov.bit_width &&
                   ty_is_int(ot) && ot.size == want_sz;
        };
        auto eval_rval = [&](const A64ExclusiveAsm::Operand& op, unsigned max_sz) -> bool {
            cur.pos = op.begin; cur.end = op.end;
            ExprVal iv = gen_assign(depth + 1);
            const auto& it = env->types[ty_decay(*env, iv.type_id)];
            return cur.pos == cur.end && !err_code && ty_is_int(it) && it.size <= max_sz;
        };
        auto inval_out = [&](unsigned idx) {
            if (fx.args[idx].begin + 1 == fx.args[idx].end && cur.kinds[fx.args[idx].begin] == TK_IDENT) {
                int lid = find_local(cur.vals[fx.args[idx].begin], cur.src + cur.offs[fx.args[idx].begin], cur.lens[fx.args[idx].begin]);
                if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
            }
        };

        if (fx.kind == A64FutexAsm::LsuiSwapDesc) {
            ExprVal old_lv{}, ret_lv{};
            if (!eval_lval(fx.args[0], 8, old_lv)) return false;
            int32_t old_addr_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, old_addr_slot, RAX);
            emit_load(old_lv.type_id, RAX, 0, old_lv.addr_space);
            int32_t old_val_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, old_val_slot, RAX);
            if (!eval_mem(fx.args[1], 8)) return false;
            int32_t addr_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, addr_slot, RAX);
            if (!eval_lval(fx.args[2], 4, ret_lv)) return false;
            int32_t ret_addr_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, ret_addr_slot, RAX);
            emit_load(ret_lv.type_id, RAX, 0, ret_lv.addr_space);
            int32_t ret_val_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, ret_val_slot, RAX);
            if (!eval_rval(fx.args[3], 8)) return false;
            int32_t new_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, new_slot, RAX);
            unsigned id = alloc_fx_ex(fx.ex_type1, 4);
            if (!id) return false;

            a.asm_barrier();
            a.mov_rm64(RCX, RBP, addr_slot);    // x3 = addr
            a.mov_rm64(R10, RBP, old_val_slot); // x10 = old
            a.mov_rm64(R11, RBP, new_slot);     // x11 = new
            a.mov_rm32(RAX, RBP, ret_val_slot); // w8 = ret
            a.a64_system(fx.insn_word, id, 1);  // 1: cast/cas x10, x11, [x3]; 2:
            a.mov_mr64(RBP, old_val_slot, R10);
            a.asm_barrier();
            a.mov_rm64(RCX, RBP, ret_addr_slot);
            emit_store(ret_lv.type_id, RCX, 0, ret_lv.addr_space);
            a.mov_rm64(RAX, RBP, old_val_slot);
            a.mov_rm64(RCX, RBP, old_addr_slot);
            emit_store(old_lv.type_id, RCX, 0, old_lv.addr_space);
            inval_out(0); inval_out(2);
            ++const_memo_epoch;
            return true;
        }

        if (fx.kind == A64FutexAsm::LlscSwapDesc) {
            ExprVal ret_lv{}, tmp_lv{};
            if (!eval_lval(fx.args[0], 4, ret_lv)) return false;
            int32_t ret_addr_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, ret_addr_slot, RAX);
            emit_load(ret_lv.type_id, RAX, 0, ret_lv.addr_space);
            int32_t ret_val_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, ret_val_slot, RAX);
            if (!eval_mem(fx.args[1], 8)) return false;
            int32_t addr_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, addr_slot, RAX);
            if (!eval_lval(fx.args[2], 8, tmp_lv)) return false;
            int32_t tmp_addr_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, tmp_addr_slot, RAX);
            if (!eval_rval(fx.args[3], 8)) return false;
            int32_t old_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, old_slot, RAX);
            if (!eval_rval(fx.args[4], 8)) return false;
            int32_t new_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, new_slot, RAX);
            unsigned id1 = alloc_fx_ex(fx.ex_type1, 16);
            unsigned id2 = alloc_fx_ex(fx.ex_type2, 4);
            if (!id1 || !id2) return false;

            a.asm_barrier();
            a.mov_rm64(RCX, RBP, addr_slot);    // x3 = addr
            a.mov_rm64(R11, RBP, old_slot);     // x11 = old
            a.mov_rm64(RDX, RBP, new_slot);     // x2 = new
            a.mov_rm32(RAX, RBP, ret_val_slot); // w8 = ret
            a.a64_system(0xf9800071u);          // prfm pstl1strm, [x3]
            a.a64_system(0xc85f7c6au, id1, 1);  // 1: ldxr x10, [x3]
            a.a64_system(0xcb0b014au);          // sub x10, x10, x11
            a.a64_system(0xb500004au);          // cbnz x10, 3f (+8)
            a.a64_system(0xc808fc62u, id2, 1);  // 2: stlxr w8, x2, [x3]
            a.mov_mr64(RBP, old_slot, R10);     // save tmp
            a.asm_barrier();
            a.mov_rm64(RCX, RBP, ret_addr_slot);
            emit_store(ret_lv.type_id, RCX, 0, ret_lv.addr_space);
            a.mov_rm64(RAX, RBP, old_slot);
            a.mov_rm64(RCX, RBP, tmp_addr_slot);
            emit_store(tmp_lv.type_id, RCX, 0, tmp_lv.addr_space);
            inval_out(0); inval_out(2);
            ++const_memo_epoch;
            return true;
        }

        if (fx.kind == A64FutexAsm::LsuiOp || fx.kind == A64FutexAsm::LsuiCas64) {
            bool is64 = (fx.kind == A64FutexAsm::LsuiCas64);
            unsigned w = is64 ? 8u : 4u;
            ExprVal ret_lv{}, old_lv{};
            if (!eval_lval(fx.args[0], 4, ret_lv)) return false;
            int32_t ret_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, ret_slot, RAX);
            if (!eval_mem(fx.args[1], w)) return false;
            int32_t uaddr_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, uaddr_slot, RAX);
            if (!eval_lval(fx.args[2], w, old_lv)) return false;
            int32_t old_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, old_slot, RAX);
            if (!eval_rval(fx.args[3], w)) return false;
            int32_t in_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, in_slot, RAX);
            unsigned id = alloc_fx_ex(fx.ex_type1, 4);
            if (!id) return false;

            a.asm_barrier();
            a.mov_rm64(RCX, RBP, uaddr_slot); // x3 = uaddr
            if (is64) {
                a.mov_rm64(R11, RBP, in_slot); // x11 = newval
                a.mov_rm64(R10, RBP, old_slot);
                emit_load(old_lv.type_id, R10, 0, old_lv.addr_space);
                a.mov_rr64(R10, RAX);          // x10 = *oldval
            } else {
                a.mov_rm32(R10, RBP, in_slot); // w10 = oparg
            }
            a.mov_rm64(R8, RBP, ret_slot);
            emit_load(ret_lv.type_id, R8, 0, ret_lv.addr_space); // w8 = ret
            a.a64_system(fx.insn_word, id, 1); // 1: ldt*al / casalt; 2:
            a.asm_barrier();
            a.mov_rm64(RCX, RBP, ret_slot);
            emit_store(ret_lv.type_id, RCX, 0, ret_lv.addr_space);
            a.mov_rr64(RAX, is64 ? R10 : R11);
            a.mov_rm64(RCX, RBP, old_slot);
            emit_store(old_lv.type_id, RCX, 0, old_lv.addr_space);
            inval_out(0); inval_out(2);
            ++const_memo_epoch;
            return true;
        }

        // LLSC_FUTEX_ATOMIC_OP / __llsc_futex_cmpxchg
        bool is_cas = (fx.kind == A64FutexAsm::LlscCmpxchg);
        ExprVal ret_lv{}, old_lv{}, loops_lv{};
        if (!eval_lval(fx.args[0], 4, ret_lv)) return false;
        int32_t ret_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, ret_slot, RAX);
        if (!eval_lval(fx.args[1], 4, old_lv)) return false;
        int32_t old_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, old_slot, RAX);
        if (!eval_mem(fx.args[2], 4)) return false;
        int32_t uaddr_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, uaddr_slot, RAX);
        if (!eval_lval(fx.args[4], 4, loops_lv)) return false;
        int32_t loops_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, loops_slot, RAX);
        if (!eval_rval(fx.args[5], 8)) return false;
        int32_t in0_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, in0_slot, RAX);
        if (!eval_rval(fx.args[6], 8)) return false;
        int32_t in1_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, in1_slot, RAX);
        int32_t in2_slot = 0;
        if (is_cas) {
            if (!eval_rval(fx.args[7], 8)) return false;
            in2_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, in2_slot, RAX);
        }
        unsigned id1 = alloc_fx_ex(fx.ex_type1, is_cas ? 36 : 28);
        unsigned id2 = alloc_fx_ex(fx.ex_type2, is_cas ? 24 : 20);
        if (!id1 || !id2) return false;

        a.asm_barrier();
        a.mov_rm64(RCX, RBP, uaddr_slot); // x3 = uaddr
        a.mov_rm32(R8, RBP, in0_slot);    // w4 = oparg / oldval
        a.mov_rm32(R9, RBP, in1_slot);    // w5 = err / newval
        if (is_cas) a.mov_rm32(RSI, RBP, in2_slot); // w1 = err
        a.mov_rm64(R11, RBP, loops_slot);
        emit_load(loops_lv.type_id, R11, 0, loops_lv.addr_space);
        a.mov_rr32(R11, RAX);             // w11 = loops
        if (is_cas) {
            a.mov_rm64(R10, RBP, ret_slot);
            emit_load(ret_lv.type_id, R10, 0, ret_lv.addr_space); // w8 = ret
        }
        a.a64_system(0xf9800071u);             // prfm pstl1strm, [x3]
        a.a64_system(0x885f7c6au, id1, 1);     // 1: ldxr w10, [x3]
        if (!is_cas) {
            a.a64_system(fx.insn_word);        // add/orr/and/eor/mov w9, ...
            a.a64_system(0x8808fc69u, id2, 1); // 2: stlxr w8, w9, [x3]
            a.a64_system(0x34000088u);         // cbz w8, 3f
            a.a64_system(0x4b08016bu);         // sub w11, w11, w8
            a.a64_system(0x35ffff6bu);         // cbnz w11, 1b
            a.a64_system(0x2a0503e8u);         // mov w8, w5
            a.a64_system(0xd5033bbfu);         // 3: dmb ish
        } else {
            a.a64_system(0x4a040149u);         // eor w9, w10, w4
            a.a64_system(0x350000e9u);         // cbnz w9, 4f
            a.a64_system(0x8809fc65u, id2, 1); // 2: stlxr w9, w5, [x3]
            a.a64_system(0x34000089u);         // cbz w9, 3f
            a.a64_system(0x4b09016bu);         // sub w11, w11, w9
            a.a64_system(0x35ffff4bu);         // cbnz w11, 1b
            a.a64_system(0x2a0103e8u);         // mov w8, w1
            a.a64_system(0xd5033bbfu);         // 3: dmb ish
        }
        a.asm_barrier();
        a.mov_rm64(RCX, RBP, ret_slot);
        emit_store(ret_lv.type_id, RCX, 0, ret_lv.addr_space);
        a.mov_rr32(RAX, R10);
        a.mov_rm64(RCX, RBP, old_slot);
        emit_store(old_lv.type_id, RCX, 0, old_lv.addr_space);
        a.mov_rr32(RAX, R11);
        a.mov_rm64(RCX, RBP, loops_slot);
        emit_store(loops_lv.type_id, RCX, 0, loops_lv.addr_space);
        inval_out(0); inval_out(1); inval_out(3); inval_out(4);
        ++const_memo_epoch;
        return true;
    }

    // Linux arm64 FPSIMD / SVE register save/restore/flush templates (arch/arm64/include/asm/fpsimd.h).
    template<class Decoder>
    __device__ __noinline__ bool gen_a64_fpsimd_sve(const char* text, unsigned len, int depth, Decoder& decode) {
        unsigned p = 0;
        auto hsp = [&]() { while (p < len && (text[p] == ' ' || text[p] == '\t')) ++p; };
        auto take = [&](const char* s) {
            hsp();
            unsigned j = p;
            while (*s) if (j >= len || text[j++] != *s++) return false;
            p = j; return true;
        };
        auto eol = [&]() { hsp(); if (p < len && text[p] == '\n') { ++p; return true; } return false; };
        auto skip_tail = [&]() { while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p; return p == len; };
        auto skip_balanced_arg = [&]() -> bool {
            if (!cur.match(TK_LPAREN)) return false;
            unsigned lv = 1;
            while (lv && cur.pos < cur.end) {
                if (cur.kind() == TK_LPAREN) ++lv;
                if (cur.kind() == TK_RPAREN) --lv;
                ++cur.pos;
            }
            return lv == 0;
        };

        // 1. __FPSIMD_PREAMBLE: `.arch_extension fp\n .arch_extension simd\n`
        if (take(".arch_extension") && take("fp") && eol() &&
            take(".arch_extension") && take("simd") && eol()) {
            unsigned body = p;
            // 1a. fpsimd_save_vregs / fpsimd_load_vregs: 16 lines of stp/ldp q{2k}, q{2k+1}, [%[vregs], #16 * {2k}]
            bool is_save = take("stp");
            bool is_load = !is_save && take("ldp");
            if (is_save || is_load) {
                p = body;
                bool ok = true;
                for (unsigned k = 0; k < 16 && ok; ++k) {
                    char buf[40];
                    unsigned q0 = 2u * k, q1 = 2u * k + 1u;
                    if (!take(is_save ? "stp" : "ldp")) { ok = false; break; }
                    auto take_q = [&](unsigned q) {
                        hsp();
                        if (p >= len || text[p++] != 'q') return false;
                        if (q >= 10) { if (p >= len || text[p++] != (char)('0' + q / 10)) return false; }
                        return p < len && text[p++] == (char)('0' + q % 10);
                    };
                    auto take_u = [&](unsigned v) {
                        hsp();
                        if (v >= 10) { if (p >= len || text[p++] != (char)('0' + v / 10)) return false; }
                        return p < len && text[p++] == (char)('0' + v % 10);
                    };
                    (void)buf;
                    if (!take_q(q0) || !take(",") || !take_q(q1) || !take(",") ||
                        !take("[%[vregs]") || !take(",") || !take("#16") || !take("*") ||
                        !take_u(q0) || !take("]")) { ok = false; break; }
                    if (k < 15 && !eol()) { ok = false; break; }
                }
                if (ok && skip_tail()) {
                    char cc[8];
                    if (is_save) {
                        if (!cur.match(TK_COLON) || decode(cc, sizeof(cc)) != 2 || cc[0] != '=' || cc[1] != 'Q' ||
                            !skip_balanced_arg() || !cur.match(TK_COLON)) return false;
                    } else {
                        if (!cur.match(TK_COLON) || !cur.match(TK_COLON) ||
                            decode(cc, sizeof(cc)) != 1 || cc[0] != 'Q' ||
                            !skip_balanced_arg() || !cur.match(TK_COMMA)) return false;
                    }
                    if (!cur.match(TK_LBRACK) || cur.kind() != TK_IDENT ||
                        cur.tok_val() != decl_fnv1a_cstr("vregs") || (++cur.pos, !cur.match(TK_RBRACK)) ||
                        decode(cc, sizeof(cc)) != 1 || cc[0] != 'r' || !cur.match(TK_LPAREN)) return false;
                    ExprVal ptr = gen_assign(depth + 1);
                    const TypeRec& pt = env->types[ty_decay(*env, ptr.type_id)];
                    if ((pt.kind != TY_PTR && (!ty_is_int(pt) || pt.size != 8)) || !cur.match(TK_RPAREN)) return false;
                    if (cur.match(TK_COLON) && cur.pos < cur.end) {
                        char cl[16];
                        unsigned cn = decode(cl, sizeof(cl));
                        if (!dev_streq_cstr(cl, cn, "memory")) return false;
                    }
                    if (cur.pos != cur.end) return false;
                    a.mov_rr64(RCX, RAX); // x3 = vregs
                    a.asm_barrier();
                    uint32_t base_op = is_save ? 0xad000060u : 0xad400060u;
                    for (unsigned k = 0; k < 16; ++k) {
                        a.a64_system(base_op | ((2u * k) << 15) | ((2u * k + 1u) << 10) | (2u * k));
                    }
                    a.asm_barrier();
                    ++const_memo_epoch;
                    return true;
                }
                return false;
            }
            // 1b. sve_flush_live (part 1): `.irp n,0..31\n mov v\n\().16b, v\n\().16b\n .endr`
            p = body;
            if (take(".irp") && take("n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31") &&
                eol() && take("mov") && take("v\\n\\().16b") && take(",") && take("v\\n\\().16b") &&
                eol() && take(".endr") && skip_tail() && cur.pos == cur.end) {
                a.asm_barrier();
                for (unsigned n = 0; n < 32; ++n)
                    a.a64_system(0x4ea01c00u | (n << 16) | (n << 5) | n);
                a.asm_barrier();
                return true;
            }
            return false;
        }

        // 2. __SME_PREAMBLE: `.arch_extension sme\n` (sme_get_vl, __sme_save_za, __sme_load_za)
        p = 0;
        if (take(".arch_extension") && take("sme") && eol()) {
            unsigned body = p;
            // 2a. sme_get_vl: `rdsvl %x[vl], #1`
            if (take("rdsvl") && take("%x[vl]") && take(",") && take("#1") && skip_tail()) {
                char oc[8];
                if (!cur.match(TK_COLON) || !cur.match(TK_LBRACK) || cur.kind() != TK_IDENT ||
                    cur.tok_val() != decl_fnv1a_cstr("vl") || (++cur.pos, !cur.match(TK_RBRACK)) ||
                    decode(oc, sizeof(oc)) != 2 || oc[0] != '=' || oc[1] != 'r' || !cur.match(TK_LPAREN))
                    return false;
                unsigned dst_beg = cur.pos;
                ExprVal dst = gen_addr(depth + 1);
                unsigned dst_end = cur.pos;
                const TypeRec& dt = env->types[dst.type_id];
                if (!dst.is_lval || dst.bit_width || !ty_is_int(dt) || (dt.size != 4 && dt.size != 8) ||
                    !cur.match(TK_RPAREN) || cur.pos != cur.end) return false;
                a.mov_rr64(RCX, RAX);
                a.asm_barrier();
                a.a64_system(0x04bf5828u); // rdsvl x8, #1
                a.asm_barrier();
                emit_store(dst.type_id, RCX, 0, dst.addr_space);
                if (dst_beg + 1 == dst_end && cur.kinds[dst_beg] == TK_IDENT) {
                    int lid = find_local(cur.vals[dst_beg], cur.src + cur.offs[dst_beg], cur.lens[dst_beg]);
                    if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
                }
                ++const_memo_epoch;
                return true;
            }
            // 2b. __sme_save_za / __sme_load_za: `str/ldr za[%w[v], #0], [%[pav]]`
            p = body;
            bool is_st = take("str");
            bool is_ld = !is_st && take("ldr");
            if ((is_st || is_ld) && take("za[%w[v]") && take(",") && take("#0]") && take(",") &&
                take("[%[pav]]") && skip_tail()) {
                char ic[8], cl[16];
                if (!cur.match(TK_COLON) || !cur.match(TK_COLON) ||
                    !cur.match(TK_LBRACK) || cur.kind() != TK_IDENT || cur.tok_val() != decl_fnv1a_cstr("v") ||
                    (++cur.pos, !cur.match(TK_RBRACK)) || decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' ||
                    !cur.match(TK_LPAREN)) return false;
                ExprVal vv = gen_assign(depth + 1);
                if (!ty_is_int(env->types[ty_decay(*env, vv.type_id)]) || !cur.match(TK_RPAREN) ||
                    !cur.match(TK_COMMA)) return false;
                int32_t v_slot = alloc_stack(8, 8);
                a.mov_mr64(RBP, v_slot, RAX);
                if (!cur.match(TK_LBRACK) || cur.kind() != TK_IDENT || cur.tok_val() != decl_fnv1a_cstr("pav") ||
                    (++cur.pos, !cur.match(TK_RBRACK)) || decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' ||
                    !cur.match(TK_LPAREN)) return false;
                ExprVal pv = gen_assign(depth + 1);
                const TypeRec& pt = env->types[ty_decay(*env, pv.type_id)];
                if ((pt.kind != TY_PTR && (!ty_is_int(pt) || pt.size != 8)) || !cur.match(TK_RPAREN) ||
                    !cur.match(TK_COLON) || decode(cl, sizeof(cl)) != 6 || !dev_streq_cstr(cl, 6, "memory") ||
                    cur.pos != cur.end) return false;
                int32_t p_slot = alloc_stack(8, 8);
                a.mov_mr64(RBP, p_slot, RAX);
                // Load pav -> x3 first, then v -> x8 -> w12 (so large RBP disp on pav cannot clobber w12).
                a.asm_barrier();
                a.mov_rm64(RCX, RBP, p_slot);           // x3 = pav
                a.mov_rm64(RAX, RBP, v_slot);           // w8 = v
                a.a64_system(0x2a0803ecu);              // mov w12, w8
                a.a64_system(is_st ? 0xe1200060u : 0xe1000060u); // str/ldr za[w12, #0], [x3]
                a.asm_barrier();
                return true;
            }
            return false;
        }

        // 3. __SVE_PREAMBLE: `.arch_extension sve\n`
        p = 0;
        if (!take(".arch_extension") || !take("sve") || !eol()) return false;
        unsigned body = p;
        // 2a. sve_get_vl: `rdvl %x[vl], #1`
        if (take("rdvl") && take("%x[vl]") && take(",") && take("#1") && skip_tail()) {
            char oc[8];
            if (!cur.match(TK_COLON) || !cur.match(TK_LBRACK) || cur.kind() != TK_IDENT ||
                cur.tok_val() != decl_fnv1a_cstr("vl") || (++cur.pos, !cur.match(TK_RBRACK)) ||
                decode(oc, sizeof(oc)) != 2 || oc[0] != '=' || oc[1] != 'r' || !cur.match(TK_LPAREN))
                return false;
            unsigned dst_beg = cur.pos;
            ExprVal dst = gen_addr(depth + 1);
            unsigned dst_end = cur.pos;
            const TypeRec& dt = env->types[dst.type_id];
            if (!dst.is_lval || dst.bit_width || !ty_is_int(dt) || (dt.size != 4 && dt.size != 8) ||
                !cur.match(TK_RPAREN) || cur.pos != cur.end) return false;
            a.mov_rr64(RCX, RAX);
            a.asm_barrier();
            a.a64_system(0x04bf5028u); // rdvl x8, #1
            a.asm_barrier();
            emit_store(dst.type_id, RCX, 0, dst.addr_space);
            if (dst_beg + 1 == dst_end && cur.kinds[dst_beg] == TK_IDENT) {
                int lid = find_local(cur.vals[dst_beg], cur.src + cur.offs[dst_beg], cur.lens[dst_beg]);
                if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
            }
            ++const_memo_epoch;
            return true;
        }
        // 2b. __sve_{save,load}_z: `.irp n,0..31\n str/ldr z\n, [%[zregs], #\n, MUL VL]\n .endr`
        p = body;
        if (take(".irp") && take("n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31") && eol()) {
            bool is_st = take("str");
            bool is_ld = !is_st && take("ldr");
            if ((is_st || is_ld) && take("z\\n") && take(",") && take("[%[zregs]") && take(",") &&
                take("#\\n") && take(",") && take("MUL") && take("VL]") && eol() && take(".endr") && skip_tail()) {
                char ic[8], cl[16];
                if (!cur.match(TK_COLON) || !cur.match(TK_COLON) || !cur.match(TK_LBRACK) ||
                    cur.kind() != TK_IDENT || cur.tok_val() != decl_fnv1a_cstr("zregs") ||
                    (++cur.pos, !cur.match(TK_RBRACK)) || decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' ||
                    !cur.match(TK_LPAREN)) return false;
                ExprVal ptr = gen_assign(depth + 1);
                const TypeRec& pt = env->types[ty_decay(*env, ptr.type_id)];
                if ((pt.kind != TY_PTR && (!ty_is_int(pt) || pt.size != 8)) || !cur.match(TK_RPAREN) ||
                    !cur.match(TK_COLON) || decode(cl, sizeof(cl)) != 6 || !dev_streq_cstr(cl, 6, "memory") ||
                    cur.pos != cur.end) return false;
                a.mov_rr64(RCX, RAX);
                a.asm_barrier();
                uint32_t base_op = is_st ? 0xe5804060u : 0x85804060u;
                for (unsigned n = 0; n < 32; ++n)
                    a.a64_system(base_op | (((n >> 3) & 3u) << 16) | ((n & 7u) << 10) | n);
                a.asm_barrier();
                return true;
            }
        }
        // 2c. __sve_{save,load}_p and sve_flush_live (part 2): `.irp n,0..15 ...`
        p = body;
        if (take(".irp") && take("n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15") && eol()) {
            unsigned pbody = p;
            bool is_st = take("str");
            bool is_ld = !is_st && take("ldr");
            if ((is_st || is_ld) && take("p\\n") && take(",") && take("[%[pregs]") && take(",") &&
                take("#\\n") && take(",") && take("MUL") && take("VL]") && eol()) {
                while (eol()) {}
                if (take(".endr") && skip_tail()) {
                    char ic[8], cl[16];
                    if (!cur.match(TK_COLON) || !cur.match(TK_COLON) || !cur.match(TK_LBRACK) ||
                        cur.kind() != TK_IDENT || cur.tok_val() != decl_fnv1a_cstr("pregs") ||
                        (++cur.pos, !cur.match(TK_RBRACK)) || decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' ||
                        !cur.match(TK_LPAREN)) return false;
                    ExprVal ptr = gen_assign(depth + 1);
                    const TypeRec& pt = env->types[ty_decay(*env, ptr.type_id)];
                    if ((pt.kind != TY_PTR && (!ty_is_int(pt) || pt.size != 8)) || !cur.match(TK_RPAREN) ||
                        !cur.match(TK_COLON) || decode(cl, sizeof(cl)) != 6 || !dev_streq_cstr(cl, 6, "memory") ||
                        cur.pos != cur.end) return false;
                    a.mov_rr64(RCX, RAX);
                    a.asm_barrier();
                    uint32_t base_op = is_st ? 0xe5800060u : 0x85800060u;
                    for (unsigned n = 0; n < 16; ++n)
                        a.a64_system(base_op | (((n >> 3) & 3u) << 16) | ((n & 7u) << 10) | n);
                    a.asm_barrier();
                    return true;
                }
            }
            p = pbody;
            if (take("pfalse") && take("p\\n\\().b") && eol() && take(".endr") && eol() &&
                take("wrffr") && take("p0.b") && skip_tail() && cur.pos == cur.end) {
                a.asm_barrier();
                for (unsigned n = 0; n < 16; ++n) a.a64_system(0x2518e400u | n);
                a.a64_system(0x25289000u); // wrffr p0.b
                a.asm_barrier();
                return true;
            }
        }
        // 2d. __sve_save_p ffr (`rdffr`/`pfalse` + `str p0, [%[pffr]]` + `ldr p0, [%[pregs]]`)
        p = body;
        {
            bool is_rdffr = take("rdffr");
            bool is_pfalse = !is_rdffr && take("pfalse");
            if ((is_rdffr || is_pfalse) && take("p0.b") && eol() &&
                take("str") && take("p0") && take(",") && take("[%[pffr]]") && eol() &&
                take("ldr") && take("p0") && take(",") && take("[%[pregs]]") && skip_tail()) {
                char ic[8], cl[16];
                if (!cur.match(TK_COLON) || !cur.match(TK_COLON) ||
                    !cur.match(TK_LBRACK) || cur.kind() != TK_IDENT || cur.tok_val() != decl_fnv1a_cstr("pregs") ||
                    (++cur.pos, !cur.match(TK_RBRACK)) || decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' ||
                    !cur.match(TK_LPAREN)) return false;
                ExprVal pregs_v = gen_assign(depth + 1);
                if (!cur.match(TK_RPAREN) || !cur.match(TK_COMMA)) return false;
                int32_t pregs_slot = alloc_stack(8, 8);
                a.mov_mr64(RBP, pregs_slot, RAX);
                if (!cur.match(TK_LBRACK) || cur.kind() != TK_IDENT || cur.tok_val() != decl_fnv1a_cstr("pffr") ||
                    (++cur.pos, !cur.match(TK_RBRACK)) || decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' ||
                    !cur.match(TK_LPAREN)) return false;
                ExprVal pffr_v = gen_assign(depth + 1);
                (void)pregs_v; (void)pffr_v;
                if (!cur.match(TK_RPAREN) || !cur.match(TK_COLON) ||
                    decode(cl, sizeof(cl)) != 6 || !dev_streq_cstr(cl, 6, "memory") || cur.pos != cur.end)
                    return false;
                a.mov_rr64(R8, RAX);             // x4 = pffr
                a.mov_rm64(RCX, RBP, pregs_slot);// x3 = pregs
                a.asm_barrier();
                a.a64_system(is_rdffr ? 0x2519f000u : 0x2518e400u); // rdffr/pfalse p0.b
                a.a64_system(0xe5800080u);                          // str p0, [x4]
                a.a64_system(0x85800060u);                          // ldr p0, [x3]
                a.asm_barrier();
                return true;
            }
        }
        // 2e. __sve_load_p ffr (`ldr p0, [%[pffr]]` + `wrffr p0.b`)
        p = body;
        if (take("ldr") && take("p0") && take(",") && take("[%[pffr]]") && eol() &&
            take("wrffr") && take("p0.b") && skip_tail()) {
            char ic[8], cl[16];
            if (!cur.match(TK_COLON) || !cur.match(TK_COLON) ||
                !cur.match(TK_LBRACK) || cur.kind() != TK_IDENT || cur.tok_val() != decl_fnv1a_cstr("pffr") ||
                (++cur.pos, !cur.match(TK_RBRACK)) || decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' ||
                !cur.match(TK_LPAREN)) return false;
            ExprVal pffr_v = gen_assign(depth + 1);
            (void)pffr_v;
            if (!cur.match(TK_RPAREN) || !cur.match(TK_COLON) ||
                decode(cl, sizeof(cl)) != 6 || !dev_streq_cstr(cl, 6, "memory") || cur.pos != cur.end)
                return false;
            a.mov_rr64(RCX, RAX); // x3 = pffr
            a.asm_barrier();
            a.a64_system(0x85800060u); // ldr p0, [x3]
            a.a64_system(0x25289000u); // wrffr p0.b
            a.asm_barrier();
            return true;
        }
        return false;
    }

    // Linux arm64 KVM PACGA(d, n, m) (arch/arm64/kvm/pauth.c).
    template<class Decoder>
    __device__ __noinline__ bool gen_a64_pacga(const char* text, unsigned len, int depth, Decoder& decode) {
        unsigned p = 0;
        auto hsp = [&]() { while (p < len && (text[p] == ' ' || text[p] == '\t')) ++p; };
        auto take = [&](const char* s) {
            hsp();
            unsigned j = p;
            while (*s) if (j >= len || text[j++] != *s++) return false;
            p = j; return true;
        };
        if (!a64_consume_gpr_nums(text, len, p)) return false;
        unsigned body = p;
        // SME2 __sme_save_zt / __sme_load_zt: `.inst 0xe13f8000 | ((.L__gpr_num_%[pzt]) << 5)` (str/ldr zt0, [pzt])
        if (take(".inst")) {
            bool is_st = take("0xe13f8000") || take("0xE13F8000");
            bool is_ld = !is_st && (take("0xe11f8000") || take("0xE11F8000"));
            if ((is_st || is_ld) && take("|") && take("((") && take(".L__gpr_num_%[pzt])") &&
                take("<<") && take("5)")) {
                while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
                if (p == len) {
                    char ic[8], cl[16];
                    if (!cur.match(TK_COLON) || !cur.match(TK_COLON) ||
                        !cur.match(TK_LBRACK) || cur.kind() != TK_IDENT || cur.tok_val() != decl_fnv1a_cstr("pzt") ||
                        (++cur.pos, !cur.match(TK_RBRACK)) || decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' ||
                        !cur.match(TK_LPAREN)) return false;
                    ExprVal pv = gen_assign(depth + 1);
                    const TypeRec& pt = env->types[ty_decay(*env, pv.type_id)];
                    if ((pt.kind != TY_PTR && (!ty_is_int(pt) || pt.size != 8)) || !cur.match(TK_RPAREN) ||
                        !cur.match(TK_COLON) || decode(cl, sizeof(cl)) != 6 || !dev_streq_cstr(cl, 6, "memory") ||
                        cur.pos != cur.end) return false;
                    a.mov_rr64(RCX, RAX); // x3 = pzt
                    a.asm_barrier();
                    a.a64_system(is_st ? 0xe13f8060u : 0xe11f8060u); // str/ldr zt0, [x3]
                    a.asm_barrier();
                    return true;
                }
                return false;
            }
        }
        p = body;
        if (!take(".inst") || !take("0x9AC03000") || !take("|") ||
            !take("(") || !take(".L__gpr_num_%[Rd]") || !take("<<") || !take("0") || !take(")") || !take("|") ||
            !take("(") || !take(".L__gpr_num_%[Rn]") || !take("<<") || !take("5") || !take(")") || !take("|") ||
            !take("(") || !take(".L__gpr_num_%[Rm]") || !take("<<") || !take("16") || !take(")")) return false;
        while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
        if (p != len) return false;

        char oc[8], ic[8];
        if (!cur.match(TK_COLON) || !cur.match(TK_LBRACK) || cur.kind() != TK_IDENT ||
            cur.tok_val() != decl_fnv1a_cstr("Rd") || (++cur.pos, !cur.match(TK_RBRACK)) ||
            decode(oc, sizeof(oc)) != 2 || oc[0] != '=' || oc[1] != 'r' || !cur.match(TK_LPAREN))
            return false;
        unsigned dst_beg = cur.pos;
        ExprVal dst = gen_addr(depth + 1);
        unsigned dst_end = cur.pos;
        const TypeRec& dt = env->types[dst.type_id];
        if (!dst.is_lval || dst.bit_width || !ty_is_int(dt) || dt.size != 8 ||
            !cur.match(TK_RPAREN) || !cur.match(TK_COLON)) return false;
        int32_t dst_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, dst_slot, RAX);
        if (!cur.match(TK_LBRACK) || cur.kind() != TK_IDENT || cur.tok_val() != decl_fnv1a_cstr("Rn") ||
            (++cur.pos, !cur.match(TK_RBRACK)) || decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' ||
            !cur.match(TK_LPAREN)) return false;
        ExprVal rn_v = gen_assign(depth + 1);
        if (!ty_is_int(env->types[ty_decay(*env, rn_v.type_id)]) || !cur.match(TK_RPAREN) || !cur.match(TK_COMMA))
            return false;
        int32_t rn_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, rn_slot, RAX);
        if (!cur.match(TK_LBRACK) || cur.kind() != TK_IDENT || cur.tok_val() != decl_fnv1a_cstr("Rm") ||
            (++cur.pos, !cur.match(TK_RBRACK)) || decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' ||
            !cur.match(TK_LPAREN)) return false;
        ExprVal rm_v = gen_assign(depth + 1);
        if (!ty_is_int(env->types[ty_decay(*env, rm_v.type_id)]) || !cur.match(TK_RPAREN) || cur.pos != cur.end)
            return false;
        a.mov_rr64(R10, RAX);          // x10 = Rm
        a.mov_rm64(RAX, RBP, rn_slot); // x8 = Rn
        a.asm_barrier();
        a.a64_system(0xaa0803e9u);     // mov x9, x8
        a.a64_system(0x9aca3128u);     // pacga x8, x9, x10
        a.asm_barrier();
        a.mov_rm64(RCX, RBP, dst_slot);
        emit_store(dst.type_id, RCX, 0, dst.addr_space);
        if (dst_beg + 1 == dst_end && cur.kinds[dst_beg] == TK_IDENT) {
            int lid = find_local(cur.vals[dst_beg], cur.src + cur.offs[dst_beg], cur.lens[dst_beg]);
            if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
        }
        ++const_memo_epoch;
        return true;
    }

    // Linux arm64 __kvm_at(at_op, addr) with __KVM_EXTABLE(1b, 2b) (arch/arm64/include/asm/kvm_asm.h).
    template<class Decoder>
    __device__ __noinline__ bool gen_a64_kvm_at(const char* text, unsigned len, int depth, Decoder& decode) {
        unsigned p = 0;
        auto hsp = [&]() { while (p < len && (text[p] == ' ' || text[p] == '\t')) ++p; };
        auto take = [&](const char* s) {
            hsp();
            unsigned j = p;
            while (*s) if (j >= len || text[j++] != *s++) return false;
            p = j; return true;
        };
        auto eol = [&]() { hsp(); if (p < len && text[p] == '\n') { ++p; return true; } return false; };
        auto number = [&]() -> unsigned {
            hsp();
            if (p >= len || text[p] < '0' || text[p] > '9') return 32;
            unsigned v = text[p++] - '0';
            if (!v) return 0;
            while (p < len && text[p] >= '0' && text[p] <= '9') {
                v = v * 10u + (unsigned)(text[p++] - '0');
                if (v >= 32) return 32;
            }
            return v;
        };
        if (!take("mrs") || !take("%1") || !take(",") || !take("spsr_el2") || !eol() ||
            !take("mrs") || !take("%2") || !take(",") || !take("elr_el2") || !eol() ||
            !take("1:") || !a64_consume_gpr_nums(text, len, p) ||
            !take(".macro") || !take("msr_s,") || !take("sreg,") || !take("rt") || !eol() ||
            !take(".inst") || !take("(0xd5000000|(\\sreg)|(.L__gpr_num_\\rt))") || !eol() ||
            !take(".endm") || !eol() || !take("msr_s") || !take("(")) return false;

        unsigned at_code = 0xd5000000u;
        const unsigned shift[] = {19, 16, 12, 8, 5}, limit[] = {3, 7, 15, 15, 7};
        for (unsigned i = 0; i < 5; ++i) {
            if ((i && !take("|")) || !take("((")) return false;
            unsigned es = p;
            int pd = 1;
            while (p < len && pd > 0) {
                if (text[p] == '(') ++pd;
                else if (text[p] == ')') --pd;
                if (pd > 0) ++p;
            }
            if (pd != 0) return false;
            const char* sub = text + es;
            unsigned slen = p - es;
            ++p;
            a64_trim_span(sub, slen);
            uint32_t v = 0;
            if (!slen || !a64_eval_u32_expr(sub, slen, v) || v > limit[i] ||
                !take("<<") || number() != shift[i] || !take(")")) return false;
            at_code |= v << shift[i];
        }
        unsigned op0 = (at_code >> 19) & 3u, crn = (at_code >> 12) & 15u;
        if (op0 != 1u || crn != 7u) return false; // AT instruction space (op0=1, CRn=7)
        if (!take(")") || !take(",") || !take("%3") || !eol() ||
            !take(".purgem") || !take("msr_s") || !eol()) return false;
        while (eol()) {}
        if (!take("isb") || !eol() ||
            !take("b") || !take("9f") || !eol() ||
            !take("2:") || !take("msr") || !take("spsr_el2") || !take(",") || !take("%1") || !eol() ||
            !take("msr") || !take("elr_el2") || !take(",") || !take("%2") || !eol() ||
            !take("mov") || !take("%w0") || !take(",") || !take("%4") || !eol() ||
            !take("9:") || !eol() ||
            !take(".pushsection") || !take("__kvm_ex_table") || !take(",") || !take("\"a\"") || !eol() ||
            !take(".align") || !take("3") || !eol() ||
            !take(".long") || !take("(") || !take("1b") || !take("-") || !take(".") || !take(")") ||
            !take(",") || !take("(") || !take("2b") || !take("-") || !take(".") || !take(")") || !eol() ||
            !take(".popsection")) return false;
        while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
        if (p != len) return false;

        char oc[8], ic[8];
        if (!cur.match(TK_COLON) || decode(oc, sizeof(oc)) != 2 || oc[0] != '+' || oc[1] != 'r' ||
            !cur.match(TK_LPAREN)) return false;
        unsigned err_beg = cur.pos;
        ExprVal err_lv = gen_addr(depth + 1);
        unsigned err_end = cur.pos;
        if (!err_lv.is_lval || err_lv.bit_width || !ty_is_int(env->types[err_lv.type_id]) ||
            env->types[err_lv.type_id].size != 4 || !cur.match(TK_RPAREN) || !cur.match(TK_COMMA))
            return false;
        int32_t err_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, err_slot, RAX);
        ExprVal spsr_lv{}, elr_lv{};
        int32_t spsr_slot = 0, elr_slot = 0;
        for (unsigned k = 0; k < 2; ++k) {
            if (decode(oc, sizeof(oc)) != 3 || !dev_streq_cstr(oc, 3, "=&r") || !cur.match(TK_LPAREN)) return false;
            ExprVal lv = gen_addr(depth + 1);
            if (!lv.is_lval || lv.bit_width || !ty_is_int(env->types[lv.type_id]) ||
                env->types[lv.type_id].size != 8 || !cur.match(TK_RPAREN)) return false;
            int32_t sl = alloc_stack(8, 8);
            a.mov_mr64(RBP, sl, RAX);
            if (k == 0) { spsr_lv = lv; spsr_slot = sl; if (!cur.match(TK_COMMA)) return false; }
            else { elr_lv = lv; elr_slot = sl; }
        }
        if (!cur.match(TK_COLON) || decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' || !cur.match(TK_LPAREN)) return false;
        ExprVal addr_v = gen_assign(depth + 1);
        const TypeRec& at = env->types[ty_decay(*env, addr_v.type_id)];
        if ((!ty_is_int(at) && at.kind != TY_PTR) || at.size != 8 || !cur.match(TK_RPAREN) || !cur.match(TK_COMMA))
            return false;
        int32_t addr_slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, addr_slot, RAX);
        if (decode(ic, sizeof(ic)) != 1 || ic[0] != 'i' || !cur.match(TK_LPAREN)) return false;
        unsigned ib = cur.pos, ie = cur.ts->d_match[ib - 1];
        int64_t err_imm = 0;
        if (ib >= ie || ie >= cur.end || try_eval_fast_const(ib, ie, err_imm) != 1 || ie + 1 != cur.end) return false;
        cur.pos = cur.end;

        unsigned base = tu_alloc_asm_text(*env, sizeof(A64JumpSite) + 3);
        if (base == UINT32_MAX) return false;
        unsigned id = ((base + 3) & ~3u) + 1;
        A64JumpSite site{};
        site.key = UINT32_MAX;
        site.pc = UINT32_MAX;
        site.target = UINT32_MAX;
        site.capability = 0x80000u; // __kvm_ex_table
        site.alt_pc = UINT32_MAX;
        site.orig_len = 12;         // 2: is 3 insns after 1: (at, isb, b 9f)
        site.alt_len = 0;
        a64_jump_site(*env, id) = site;

        a.asm_barrier();
        a.mov_rm64(R11, RBP, addr_slot); // x11 = addr
        a.mov_ri32(R8, (uint32_t)err_imm); // w4 = err_imm
        a.mov_rm64(RCX, RBP, err_slot);
        emit_load(err_lv.type_id, RCX, 0, err_lv.addr_space); // w8 = __kvm_at_err
        a.a64_system(0xd53c400au);             // mrs x10, spsr_el2
        a.a64_system(0xd53c402eu);             // mrs x14, elr_el2
        a.a64_system(at_code | 11u, id, 1);    // 1: at <op>, x11
        a.a64_system(0xd5033fdfu);             // isb
        a.a64_system(0x14000004u);             // b 9f (+16)
        a.a64_system(0xd51c400au);             // 2: msr spsr_el2, x10
        a.a64_system(0xd51c402eu);             // msr elr_el2, x14
        a.a64_system(0x2a0403e8u);             // mov w8, w4
        a.asm_barrier();
        a.mov_rm64(RCX, RBP, err_slot);
        emit_store(err_lv.type_id, RCX, 0, err_lv.addr_space);
        a.mov_rr64(RAX, R10);
        a.mov_rm64(RCX, RBP, spsr_slot);
        emit_store(spsr_lv.type_id, RCX, 0, spsr_lv.addr_space);
        a.a64_system(0xaa0e03e8u);             // mov x8, x14
        a.mov_rm64(RCX, RBP, elr_slot);
        emit_store(elr_lv.type_id, RCX, 0, elr_lv.addr_space);
        if (err_beg + 1 == err_end && cur.kinds[err_beg] == TK_IDENT) {
            int lid = find_local(cur.vals[err_beg], cur.src + cur.offs[err_beg], cur.lens[err_beg]);
            if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
        }
        ++const_memo_epoch;
        return true;
    }

    // Linux arm64 __const_memcpy_toio_aligned{32,64} (arch/arm64/include/asm/io.h):
    //   N (2, 4, or 8) lines of `str %{w,x}k, [%N, #{4,8} * k]` with N `"rZ"` + 1 `"r"` inputs.
    template<class Decoder>
    __device__ __noinline__ bool gen_a64_memcpy_toio(const char* text, unsigned len, int depth, Decoder& decode) {
        unsigned p = 0;
        auto hsp = [&]() { while (p < len && (text[p] == ' ' || text[p] == '\t')) ++p; };
        auto take = [&](const char* s) {
            hsp();
            unsigned j = p;
            while (*s) if (j >= len || text[j++] != *s++) return false;
            p = j; return true;
        };
        auto eol = [&]() { hsp(); if (p < len && text[p] == '\n') { ++p; return true; } return false; };

        bool wide = false;
        unsigned cnt = 0;
        for (unsigned c : {8u, 4u, 2u}) {
            for (int w = 0; w < 2; ++w) {
                p = 0;
                bool ok = true;
                for (unsigned k = 0; k < c && ok; ++k) {
                    if (!take("str") || !take(w ? "%x" : "%w") ||
                        p >= len || text[p++] != (char)('0' + k) ||
                        !take(",") || !take("[%") || p >= len || text[p++] != (char)('0' + c) ||
                        !take(",") || !take(w ? "#8" : "#4") || !take("*") ||
                        (hsp(), p >= len || text[p++] != (char)('0' + k)) || !take("]")) {
                        ok = false; break;
                    }
                    if (k + 1 < c && !eol()) { ok = false; break; }
                }
                while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
                if (ok && p == len) { cnt = c; wide = (w != 0); break; }
            }
            if (cnt) break;
        }
        if (!cnt) return false;

        char ic[8];
        if (!cur.match(TK_COLON) || !cur.match(TK_COLON)) return false;
        int32_t val_slot[8];
        for (unsigned k = 0; k < cnt; ++k) {
            unsigned cn = decode(ic, sizeof(ic));
            if ((!dev_streq_cstr(ic, cn, "rZ") && !dev_streq_cstr(ic, cn, "r")) ||
                !cur.match(TK_LPAREN)) return false;
            ExprVal v = gen_assign(depth + 1);
            if (!ty_is_int(env->types[ty_decay(*env, v.type_id)]) || !cur.match(TK_RPAREN) || !cur.match(TK_COMMA))
                return false;
            val_slot[k] = alloc_stack(8, 8);
            a.mov_mr64(RBP, val_slot[k], RAX);
        }
        if (decode(ic, sizeof(ic)) != 1 || ic[0] != 'r' || !cur.match(TK_LPAREN)) return false;
        ExprVal to_v = gen_assign(depth + 1);
        const TypeRec& tt = env->types[ty_decay(*env, to_v.type_id)];
        if ((tt.kind != TY_PTR && (!ty_is_int(tt) || tt.size != 8)) || !cur.match(TK_RPAREN)) return false;
        if (cur.match(TK_COLON) && cur.pos < cur.end) {
            char cl[16];
            unsigned cn = decode(cl, sizeof(cl));
            if (!dev_streq_cstr(cl, cn, "memory")) return false;
        }
        if (cur.pos != cur.end) return false;

        // Caller-saved virtual regs disjoint from RCX(x3), RBP(x29), RSP(x15):
        const uint8_t vregs[8] = {RAX, R10, R11, R8, R9, RDI, RSI, RDX};
        const uint8_t pregs[8] = {8,   10,  11,  4,  5,  0,   1,   2};
        a.mov_rr64(RCX, RAX); // x3 = to
        a.asm_barrier();
        for (unsigned k = 0; k < cnt; ++k) {
            if (wide) a.mov_rm64(vregs[k], RBP, val_slot[k]);
            else a.mov_rm32(vregs[k], RBP, val_slot[k]);
        }
        uint32_t base_op = wide ? 0xf9000060u : 0xb9000060u;
        for (unsigned k = 0; k < cnt; ++k) {
            a.a64_system(base_op | (k << 10) | pregs[k]); // str w/x<r>, [x3, #k*stride]
        }
        a.asm_barrier();
        return true;
    }

    __device__ __noinline__ int a64_call_target(const char* name, unsigned len) {
        int id = tu_find_sym(*env,cur.src,env->sym_hash,fnv1a_hash(name,len),name,len);
        if (id >= 0) {
            const SymRec& sym = env->syms[id];
            return sym.kind==SYM_FUNC && !sym.asm_name_len ? id : -1;
        }
        // A .L label must be defined here. A file-scope asm definition
        // still goes through the independent whole-TU assembly check.
        if (name[0]=='.' && !a64_top_label(*env,name,len)) {
            // Only visit published symbols. Other threads can be adding
            // synthetic names and static locals during function parsing.
            for (unsigned h=0; h<TU_SYM_HASH_CAP; ++h) {
                int i=env->sym_hash[h];
                for (unsigned n=0; (unsigned)i<env->max_syms && n<env->max_syms; ++n) {
                    const SymRec& sym=env->syms[i];
                    if (sym.kind==SYM_FUNC && sym.is_defined && sym.asm_name_len==len &&
                        dev_streq(tu_str_ptr(*env,cur.src,sym.asm_name_off),len,name,len)) return i;
                    i=sym.next_hash;
                }
            }
            return -1;
        }
        return find_or_add_extern_func(name,len,TID_VOID);
    }
#endif

    // ---- Full GNU Extended Inline Assembly (`asm` / `asm volatile` / `asm goto`) ----
    __device__ __noinline__ void gen_inline_asm(int depth) {
        if constexpr (!ENABLE_INLINE_ASM) {
            cur.pos++;
            while (cur.kind() == TK_VOLATILE || cur.kind() == TK_CONST || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO) cur.pos++;
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            cur.match(TK_SEMI);
            return;
        }
        cur.pos++; // consume TK_ASM
        bool is_goto = false;
        while (cur.kind() == TK_VOLATILE || cur.kind() == TK_CONST || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO) {
            if (cur.kind() == TK_GOTO) is_goto = true;
            cur.pos++;
        }
        if (cur.kind() != TK_LPAREN) { cur.match(TK_SEMI); return; }
        uint32_t lp_save = cur.pos;
        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        uint32_t asm_end = (cur.pos > lp_save) ? (cur.pos - 1) : lp_save;
        cur.match(TK_SEMI);
        uint32_t after_semi = cur.pos;

        // Work inside [lp_save + 1, asm_end)
        TokCursor saved_cur = cur;
        cur.pos = lp_save + 1;
        cur.end = asm_end;

        // Helper: decode concatenated TK_STR tokens into dst[cap]
        auto decode_strs = [&](char* dst, uint32_t cap) -> uint32_t {
            uint32_t w = 0;
            while (cur.pos < cur.end && cur.kind() == TK_STR) {
                const char* s = cur.tok_str();
                uint32_t l = cur.tok_len();
                uint32_t i = (cur.tok_flags() & TF_WIDE) ? 2 : 1;
                uint32_t e = (l > 0) ? (l - 1) : 0;
                while (i < e) {
                    int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (unsigned char)s[i++];
                    if (w + 1 < cap) dst[w++] = (char)ch;
                }
                cur.pos++;
            }
            if (cap > 0) dst[w] = '\0';
            return w;
        };

        // 1. Decode template string (also record token span so Pass 7 re-decodes after nested-asm operands!)
        char* tpl = sc->asm_tpl;
        uint32_t tpl_tok_s = cur.pos;
        uint32_t tpl_len = decode_strs(tpl, 4095);
        uint32_t tpl_tok_e = cur.pos;

        // Fast path: empty barrier `asm volatile("" ::: "memory")` or `OPTIMIZER_HIDE_VAR`
        bool all_ws = true;
        for (uint32_t i = 0; i < tpl_len; i++) {
            char c = tpl[i];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') { all_ws = false; break; }
        }
        if (all_ws && !is_goto) {
            // Handle tied input->output empty-template asm such as Linux `RELOC_HIDE` / `SHIFT_PERCPU_PTR`:
            //   `asm("" : "=r"(__ptr) : "0"(__p))` -> pure GPU IR `__ptr = __p;` (ZERO GAS!)
            if (cur.match(TK_COLON)) {
                uint32_t out_s[8], out_e[8], out_nl[8];
                uint64_t out_nh[8];
                int n_out = 0;
                while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                    uint64_t nh = 0; uint32_t nl = 0;
                    if (cur.match(TK_LBRACK)) {
                        if (cur.kind() == TK_IDENT) { nh = cur.tok_val(); nl = cur.tok_len(); cur.pos++; }
                        cur.match(TK_RBRACK);
                    }
                    char cstr[32];
                    decode_strs(cstr, 31);
                    if (cur.kind() == TK_LPAREN) {
                        uint32_t es = cur.pos + 1;
                        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        uint32_t ee = (cur.pos > es) ? (cur.pos - 1) : es;
                        if (n_out < 8) { out_s[n_out] = es; out_e[n_out] = ee; out_nh[n_out] = nh; out_nl[n_out] = nl; n_out++; }
                    }
                    if (!cur.match(TK_COMMA)) break;
                }
                if (n_out > 0 && cur.match(TK_COLON)) {
                    uint32_t in_s[8] = {}, in_e[8] = {};
                    bool has_tied[8] = {};
                    while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                        if (cur.match(TK_LBRACK)) {
                            if (cur.kind() == TK_IDENT) cur.pos++;
                            cur.match(TK_RBRACK);
                        }
                        char cstr[32];
                        uint32_t clen = decode_strs(cstr, 31);
                        int tied = -1;
                        for (uint32_t ci = 0; ci < clen; ci++) {
                            if (cstr[ci] >= '0' && cstr[ci] <= '7') { tied = cstr[ci] - '0'; break; }
                            if (cstr[ci] == '[') {
                                uint32_t ns = ci + 1;
                                while (ci < clen && cstr[ci] != ']') ci++;
                                uint32_t nlen = ci - ns;
                                uint64_t th = fnv1a_hash(cstr + ns, nlen);
                                for (int oi = 0; oi < n_out; oi++) {
                                    if (out_nl[oi] == nlen && out_nh[oi] == th) { tied = oi; break; }
                                }
                                break;
                            }
                        }
                        if (cur.kind() == TK_LPAREN) {
                            uint32_t is = cur.pos + 1;
                            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                            uint32_t ie = (cur.pos > is) ? (cur.pos - 1) : is;
                            if (tied >= 0 && tied < n_out && out_s[tied] < out_e[tied] && is < ie) {
                                in_s[tied] = is; in_e[tied] = ie; has_tied[tied] = true;
                            }
                        }
                        if (!cur.match(TK_COMMA)) break;
                    }
                    // Evaluate all tied inputs first into temp slots, then store to outputs (safe for swaps!)
                    int32_t val_slot[8] = {};
                    uint32_t in_tid[8] = {};
                    for (int oi = 0; oi < n_out; oi++) {
                        if (!has_tied[oi]) continue;
                        cur.pos = in_s[oi]; cur.end = in_e[oi];
                        ExprVal iv = gen_assign(depth + 1);
                        in_tid[oi] = ty_decay(*env, iv.type_id);
                        val_slot[oi] = alloc_stack(8, 8);
                        a.mov_mr64(RBP, val_slot[oi], RAX);
                    }
                    for (int oi = 0; oi < n_out; oi++) {
                        if (!has_tied[oi]) continue;
                        cur.pos = out_s[oi]; cur.end = out_e[oi];
                        ExprVal lv = gen_addr(depth + 1);
                        a.push(RAX);
                        a.mov_rm64(RAX, RBP, val_slot[oi]);
                        emit_cast(in_tid[oi], lv.type_id);
                        a.pop(RCX);
                        emit_store(lv.type_id, RCX, 0, lv.addr_space);
                    }
                }
            }
            a.asm_barrier();
            cur = saved_cur;
            cur.pos = after_semi;
            return;
        }

        if (env->compile_flags & CF_AARCH64) {
#ifdef GPUCC_ARCH_D_ONLY
            // A truncated template may hide additional instructions.
            if (tpl_len==4094) {
                err_code=-102;
                cur=saved_cur;
                return;
            }
            char out_c[8], in_c[8];
            bool complete_template = tpl_len < 4094;
            if (tpl_len && tpl[tpl_len-1] == '\n') --tpl_len;
            for (uint32_t j = 0; j < tpl_len; ++j) if (tpl[j] == '\t') tpl[j] = ' ';
            unsigned first = 0;
            while (first < tpl_len && tpl[first] == ' ') ++first;
            uint32_t after_tpl = cur.pos;
            bool jump = is_goto && tpl_len<4094 && cur.match(TK_COLON) && cur.match(TK_COLON);
            bool alternative = jump && cur.kind()==TK_LBRACK && cur.kind(1)==TK_IDENT &&
                               cur.tok_val(1)==decl_fnv1a_cstr("cpucap") && cur.kind(2)==TK_RBRACK;
            if (alternative) cur.pos+=3;
            if (jump && decode_strs(in_c,sizeof(in_c))==1 && in_c[0]=='i' && cur.match(TK_LPAREN)) {
                unsigned begin=cur.pos, end=cur.ts->d_match[begin-1];
                if (begin<end && end<asm_end && asm_end-end==4 && cur.kinds[end+1]==TK_COLON &&
                    cur.kinds[end+2]==TK_COLON && cur.kinds[end+3]==TK_IDENT && num_gotos<FC_MAX_GOTOS) {
                    cur.pos=end+3;
                    bool branch=false, inline_alt=false;
                    unsigned sid=0;
                    int64_t add=0;
                    unsigned capability=0;
                    bool valid=a64_parse_jump(tpl,tpl_len,cur.tok_str(),cur.tok_len(),branch,alternative,&inline_alt);
                    if (valid && alternative && inline_alt) {
                        int64_t cap=0;
                        valid=try_eval_fast_const(begin,end,cap)==1 && cap>=0 && cap<32768;
                        if (valid) capability=(branch ? 0x10000u : 0x30000u) | (unsigned)cap;
                    } else if (valid && alternative) {
                        const char* cb="alt_cb_patch_nops";
                        unsigned len=dev_strlen(cb);
                        sid=tu_find_sym(*env,cur.src,env->sym_hash,fnv1a_hash(cb,len),cb,len);
                        int64_t cap=0;
                        valid=sid<env->num_syms && env->syms[sid].kind==SYM_FUNC &&
                              try_eval_fast_const(begin,end,cap)==1 && cap>=0 && cap<32768;
                        if (valid) capability=0x8000u | (unsigned)cap;
                    } else if (valid) {
                        valid=try_extract_global_sym_expr(begin,end,false,sid,add) && add>=0 && add<=INT32_MAX &&
                              sid<env->num_syms && env->syms[sid].kind==SYM_VAR;
                    }
                    if (valid) {
                        unsigned base=tu_alloc_asm_text(*env,sizeof(A64JumpSite)+3);
                        if (base!=UINT32_MAX) {
                            unsigned id=((base+3)&~3u)+1;
                            A64JumpSite site{};
                            site.key=inline_alt ? UINT32_MAX : sid;
                            site.addend=(unsigned)add;
                            site.pc=UINT32_MAX;
                            site.target=UINT32_MAX;
                            site.capability=capability;
                            site.alt_pc=UINT32_MAX;
                            site.orig_len=4;
                            site.alt_len=inline_alt ? 4 : 0;
                            if (inline_alt && branch) site.alt_words[0]=0xd503201fu;
                            a64_jump_site(*env,id)=site;
                            unsigned jp=a.a64_jump_label(branch,id);
                            sc->gotos[num_gotos++]={cur.tok_val(),tag_cur_off(cur.tok_off()),
                                                    cur.tok_len(),jp,cur_inline_id};
                            cur=saved_cur;
                            return;
                        }
                    }
                }
            }
            cur.pos = after_tpl;
            if (is_goto && first+2<=tpl_len && tpl[first]=='1' && tpl[first+1]==':') {
                if (!gen_a64_extable(tpl+first,tpl_len-first,true,depth,decode_strs)) err_code=-102;
                cur=saved_cur;
                return;
            }
            if (!is_goto && first+22<=tpl_len && cur.kind()==TK_COLON &&
                dev_streq_cstr(tpl+first,22,"// ____PCPU_GPRS_BEGIN")) {
                if (!gen_a64_percpu(tpl+first,tpl_len-first,depth,decode_strs)) err_code=-102;
                cur=saved_cur;
                return;
            }
            if (!is_goto && first+19<=tpl_len && cur.kind()==TK_COLON &&
                dev_streq_cstr(tpl+first,19,".arch_extension lse")) {
                if (gen_a64_lse(tpl+first,tpl_len-first,depth,decode_strs)) {
                    cur=saved_cur;
                    return;
                }
                cur.pos = after_tpl;
                if (!gen_a64_futex(tpl+first,tpl_len-first,depth,decode_strs)) err_code=-102;
                cur=saved_cur;
                return;
            }
            if (!is_goto && first+4<=tpl_len && cur.kind()==TK_COLON &&
                dev_streq_cstr(tpl+first,4,"sevl")) {
                if (gen_a64_cmpwait(tpl+first,tpl_len-first,depth,decode_strs)) {
                    cur=saved_cur;
                    return;
                }
                cur.pos = after_tpl;
            }
            if (!is_goto && first+4<=tpl_len && dev_streq_cstr(tpl+first,4,"661:")) {
                if (!gen_a64_alternative(tpl+first,tpl_len-first,depth,decode_strs)) err_code=-102;
                cur=saved_cur;
                return;
            }
            if (!is_goto && first<tpl_len && cur.kind()==TK_COLON &&
                (tpl[first]=='1' || (tpl[first]=='/' && first+1<tpl_len && tpl[first+1]=='/') ||
                 (first+4<=tpl_len && dev_streq_cstr(tpl+first,4,"prfm") && cur.kind(1)!=TK_COLON))) {
                if (tpl[first]=='1') {
                    if (gen_a64_extable(tpl+first,tpl_len-first,false,depth,decode_strs)) {
                        cur=saved_cur;
                        return;
                    }
                    cur.pos = after_tpl;
                    if (gen_a64_runtime_const(tpl+first,tpl_len-first,depth,decode_strs)) {
                        cur=saved_cur;
                        return;
                    }
                }
                cur.pos = after_tpl;
                if (gen_a64_futex(tpl+first,tpl_len-first,depth,decode_strs)) {
                    cur=saved_cur;
                    return;
                }
                cur.pos = after_tpl;
                if (gen_a64_dec_if_pos64(tpl+first,tpl_len-first,depth,decode_strs)) {
                    cur=saved_cur;
                    return;
                }
                cur.pos = after_tpl;
                if (gen_a64_cmpxchg128(tpl+first,tpl_len-first,depth,decode_strs)) {
                    cur=saved_cur;
                    return;
                }
                cur.pos = after_tpl;
                if (!gen_a64_exclusive(tpl+first,tpl_len-first,depth,decode_strs)) err_code=-102;
                cur=saved_cur;
                return;
            }
            // Linux arm64 FPSIMD/SVE/SME save/restore/flush and LSUI uaccess (.arch_extension fp/sve/sme/lsui)
            if (!is_goto && first+16<=tpl_len && dev_streq_cstr(tpl+first,16,".arch_extension ")) {
                if (gen_a64_fpsimd_sve(tpl+first,tpl_len-first,depth,decode_strs)) {
                    cur=saved_cur;
                    return;
                }
                cur.pos = after_tpl;
                if (cur.kind()==TK_COLON && gen_a64_futex(tpl+first,tpl_len-first,depth,decode_strs)) {
                    cur=saved_cur;
                    return;
                }
                cur.pos = after_tpl;
            }
            // Linux arm64 KVM PACGA (arch/arm64/kvm/pauth.c)
            if (!is_goto && first+8<=tpl_len && cur.kind()==TK_COLON &&
                dev_streq_cstr(tpl+first,4,".irp")) {
                if (gen_a64_pacga(tpl+first,tpl_len-first,depth,decode_strs)) {
                    cur=saved_cur;
                    return;
                }
                cur.pos = after_tpl;
            }
            // Linux arm64 __kvm_at (arch/arm64/include/asm/kvm_asm.h)
            if (!is_goto && first+4<=tpl_len && cur.kind()==TK_COLON &&
                dev_streq_cstr(tpl+first,3,"mrs") && (tpl[first+3]==' ' || tpl[first+3]=='\t')) {
                if (gen_a64_kvm_at(tpl+first,tpl_len-first,depth,decode_strs)) {
                    cur=saved_cur;
                    return;
                }
                cur.pos = after_tpl;
            }
            // Linux arm64 write_sysreg_hcr erratum: `dsb nsh; msr hcr_el2, %x0; isb`
            if (!is_goto && cur.kind()==TK_COLON &&
                dev_streq_cstr(tpl+first, tpl_len-first, "dsb nsh; msr hcr_el2, %x0; isb")) {
                bool ok = cur.match(TK_COLON) && cur.match(TK_COLON);
                unsigned n = ok ? decode_strs(in_c, sizeof(in_c)) : 0;
                ok = ok && (dev_streq_cstr(in_c, n, "rZ") || dev_streq_cstr(in_c, n, "r")) && cur.match(TK_LPAREN);
                if (ok) {
                    ExprVal val = gen_assign(depth + 1);
                    const TypeRec& vt = env->types[ty_decay(*env, val.type_id)];
                    ok = ty_is_int(vt) && vt.size == 8 && cur.match(TK_RPAREN) && cur.pos == asm_end;
                    if (ok) {
                        a.asm_barrier();
                        a.a64_system(0xd503379fu); // dsb nsh
                        a.a64_system(0xd51c1108u); // msr hcr_el2, x8
                        a.a64_system(0xd5033fdfu); // isb
                        a.asm_barrier();
                        cur = saved_cur;
                        return;
                    }
                }
                err_code = -102;
                cur = saved_cur;
                return;
            }
            // Linux arm64 qcom_link_stack_sanitisation (arch/arm64/kernel/proton-pack.c):
            //   mov %0, x30; .rept 16; bl . + 4; .endr; mov x30, %0
            if (!is_goto && first+4<=tpl_len && cur.kind()==TK_COLON &&
                dev_streq_cstr(tpl+first, 4, "mov ")) {
                unsigned qp = first;
                auto qsp = [&]() { while (qp < tpl_len && tpl[qp] == ' ') ++qp; };
                auto qtk = [&](const char* s) {
                    qsp(); unsigned j = qp;
                    while (*s) if (j >= tpl_len || tpl[j++] != *s++) return false;
                    qp = j; return true;
                };
                auto qeol = [&]() { qsp(); if (qp < tpl_len && tpl[qp] == '\n') { ++qp; return true; } return false; };
                if (qtk("mov") && qtk("%0") && qtk(",") && qtk("x30") && qeol() &&
                    qtk(".rept") && qtk("16") && qeol() &&
                    qtk("bl") && qtk(".") && qtk("+") && qtk("4") && qeol() &&
                    qtk(".endr") && qeol() &&
                    qtk("mov") && qtk("x30") && qtk(",") && qtk("%0")) {
                    while (qp < tpl_len && (tpl[qp] == ' ' || tpl[qp] == '\n')) ++qp;
                    if (qp == tpl_len) {
                        bool ok = cur.match(TK_COLON) && decode_strs(out_c, sizeof(out_c)) == 3 &&
                                  dev_streq_cstr(out_c, 3, "=&r") && cur.match(TK_LPAREN);
                        ExprVal dst{};
                        unsigned dst_beg = cur.pos, dst_end = cur.pos;
                        if (ok) {
                            dst = gen_addr(depth + 1);
                            dst_end = cur.pos;
                            const TypeRec& dt = env->types[dst.type_id];
                            ok = dst.is_lval && !dst.bit_width && ty_is_int(dt) && dt.size == 8 &&
                                 cur.match(TK_RPAREN) && cur.pos == asm_end;
                        }
                        if (ok) {
                            a.mov_rr64(RCX, RAX);
                            a.asm_barrier();
                            a.a64_system(0xaa1e03e8u); // mov x8, x30
                            for (unsigned k = 0; k < 16; ++k) a.a64_system(0x94000001u); // bl .+4
                            a.a64_system(0xaa0803feu); // mov x30, x8
                            a.asm_barrier();
                            emit_store(dst.type_id, RCX, 0, dst.addr_space);
                            if (dst_beg + 1 == dst_end && cur.kinds[dst_beg] == TK_IDENT) {
                                int lid = find_local(cur.vals[dst_beg], cur.src + cur.offs[dst_beg], cur.lens[dst_beg]);
                                if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
                            }
                            ++const_memo_epoch;
                            cur = saved_cur;
                            return;
                        }
                        err_code = -102;
                        cur = saved_cur;
                        return;
                    }
                }
                cur.pos = after_tpl;
            }
            // Linux arm64 __const_memcpy_toio_aligned{32,64} (arch/arm64/include/asm/io.h)
            if (!is_goto && first+4<=tpl_len && cur.kind()==TK_COLON &&
                dev_streq_cstr(tpl+first, 4, "str ")) {
                if (gen_a64_memcpy_toio(tpl+first, tpl_len-first, depth, decode_strs)) {
                    cur = saved_cur;
                    return;
                }
                cur.pos = after_tpl;
            }
            if (!is_goto && !(env->compile_flags & CF_NO_SSE) && tpl_len < 4094 &&
                cur.kind() == TK_COLON && cur.kind(1) == TK_LBRACK) {
                // Three distinct read/write locals and explicit SIMD,
                // condition-code and memory clobbers. No implicit inputs.
                A64PairAsm loop{tpl,tpl_len};
                const uint8_t registers[] = {RDI, RSI, RDX};
                int ids[3];
                bool ok = true;
                ++cur.pos;
                for (int j=0; j<3; ++j) {
                    if ((j && !cur.match(TK_COMMA)) || !cur.match(TK_LBRACK) || cur.kind() != TK_IDENT) {
                        ok = false;
                        break;
                    }
                    loop.names[j] = cur.tok_str();
                    loop.sizes[j] = cur.tok_len();
                    ++cur.pos;
                    if (!cur.match(TK_RBRACK) || decode_strs(out_c, sizeof(out_c)) != 2 ||
                        out_c[0] != '+' || out_c[1] != 'r' || !cur.match(TK_LPAREN) || cur.kind() != TK_IDENT) {
                        ok = false;
                        break;
                    }
                    ids[j] = find_local(cur.tok_val(),cur.tok_str(),cur.tok_len());
                    ++cur.pos;
                    if (ids[j] < 0 || !cur.match(TK_RPAREN)) { ok = false; break; }
                    LocalVar& v = sc->locals[ids[j]];
                    const TypeRec& t = env->types[v.type_id];
                    if (v.kind || v.known_kind > 2 || t.size != 8 || (t.kind != TY_PTR && !ty_is_int(t))) ok = false;
                    for (int k=0; k<j; ++k)
                        if (ids[k] == ids[j] || dev_streq(loop.names[j],loop.sizes[j],loop.names[k],loop.sizes[k])) ok = false;
                }
                if (ok && cur.match(TK_COLON) && cur.match(TK_COLON)) {
                    unsigned clobbers = 0;
                    do {
                        char name[16];
                        unsigned n = decode_strs(name,sizeof(name));
                        if (dev_streq_cstr(name,n,"memory")) clobbers |= 1;
                        else if (dev_streq_cstr(name,n,"cc")) clobbers |= 2;
                        else if (dev_streq_cstr(name,n,"v0")) clobbers |= 4;
                        else if (dev_streq_cstr(name,n,"v1")) clobbers |= 8;
                        else ok = false;
                    } while (cur.match(TK_COMMA));
                    if (ok && clobbers == 15 && cur.pos == asm_end) {
                        for (int j=0; j<3; ++j)
                            a.mov_rm64(registers[j], RBP, sc->locals[ids[j]].rbp_off);
                        if (loop.assemble(a)) {
                            for (int j=0; j<3; ++j) {
                                LocalVar& v = sc->locals[ids[j]];
                                a.mov_mr64(RBP, v.rbp_off, registers[j]);
                                v.known_kind = 0;
                            }
                            ++const_memo_epoch;
                            cur = saved_cur;
                            return;
                        }
                    }
                }
                err_code = -102;
                cur = saved_cur;
                return;
            }
            unsigned target = !is_goto && complete_template ? a64_bl_target(tpl+first,tpl_len-first) : 0;
            bool svc = !is_goto && dev_streq_cstr(tpl+first, tpl_len-first, "svc #0");
            uint32_t smccc_word = 0;
            if (!is_goto && !svc && !target) {
                unsigned p = first;
                if (p + 19 <= tpl_len && dev_streq_cstr(tpl + p, 19, ".arch_extension sec")) {
                    p += 19;
                    while (p < tpl_len && tpl[p] == ' ') ++p;
                    if (p < tpl_len && tpl[p] == '\n') {
                        ++p;
                        while (p < tpl_len && (tpl[p] == ' ' || tpl[p] == '\n')) ++p;
                    } else p = tpl_len;
                }
                if (p + 4 <= tpl_len && (dev_streq_cstr(tpl + p, 4, "hvc ") || dev_streq_cstr(tpl + p, 4, "smc "))) {
                    bool is_hvc = (tpl[p] == 'h');
                    p += 4;
                    while (p < tpl_len && tpl[p] == ' ') ++p;
                    if (p + 2 <= tpl_len && tpl[p] == '#' && tpl[p + 1] == '0') {
                        p += 2;
                        while (p < tpl_len && (tpl[p] == ' ' || tpl[p] == '\n')) ++p;
                        if (p == tpl_len) smccc_word = is_hvc ? 0xd4000002u : 0xd4000003u;
                    }
                }
            }
            if (target || svc || smccc_word) {
                auto local_reg = [&](bool output, bool allow_narrow) -> int {
                    char constraint[8];
                    unsigned n = decode_strs(constraint, sizeof(constraint));
                    if (!dev_streq_cstr(constraint,n,output ? "=r" : "r") ||
                        !cur.match(TK_LPAREN) || cur.kind() != TK_IDENT) return -1;
                    int id = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                    ++cur.pos;
                    if (id < 0 || !cur.match(TK_RPAREN)) return -1;
                    const LocalVar& lv = sc->locals[id];
                    const TypeRec& t = env->types[lv.type_id];
                    if (lv.kind || lv.known_kind != 5 || (t.kind != TY_PTR && !ty_is_int(t)) ||
                        (allow_narrow ? (t.size != 1 && t.size != 2 && t.size != 4 && t.size != 8)
                                      : (t.size != 4 && t.size != 8))) return -1;
                    return id;
                };
                if (smccc_word) {
                    // ARM SMCCC v1.1 (`hvc #0` / `smc #0`): 1..4 `=r` outputs in r0..r3,
                    // 1..8 `r` inputs in r0..r7, memory/cc clobbers.
                    int out_ids[4], in_ids[8];
                    unsigned n_out = 0, n_in = 0, out_mask = 0, in_mask = 0;
                    bool ok = cur.match(TK_COLON);
                    if (ok && cur.pos < asm_end && cur.kind() != TK_COLON) {
                        do {
                            int id = (n_out < 4) ? local_reg(true, false) : -1;
                            if (id < 0) { ok = false; break; }
                            unsigned reg = sc->locals[id].known_sym_id;
                            if (reg > 3 || (out_mask & (1u << reg))) { ok = false; break; }
                            out_mask |= (1u << reg);
                            out_ids[n_out++] = id;
                        } while (cur.match(TK_COMMA));
                    }
                    ok = ok && n_out > 0 && cur.match(TK_COLON);
                    if (ok && cur.pos < asm_end && cur.kind() != TK_COLON) {
                        do {
                            int id = (n_in < 8) ? local_reg(false, true) : -1;
                            if (id < 0) { ok = false; break; }
                            unsigned reg = sc->locals[id].known_sym_id;
                            if (reg > 7 || (in_mask & (1u << reg))) { ok = false; break; }
                            in_mask |= (1u << reg);
                            in_ids[n_in++] = id;
                        } while (cur.match(TK_COMMA));
                    }
                    ok = ok && n_in > 0;
                    if (ok && cur.match(TK_COLON) && cur.pos < asm_end) {
                        do {
                            char cl[16];
                            unsigned cn = decode_strs(cl, sizeof(cl));
                            if (!dev_streq_cstr(cl, cn, "memory") && !dev_streq_cstr(cl, cn, "cc")) { ok = false; break; }
                        } while (cur.match(TK_COMMA));
                    }
                    if (ok && cur.pos == asm_end) {
                        const uint8_t regs[] = {RDI, RSI, RDX, RCX, R8, R9, 16, 17};
                        a.asm_barrier();
                        for (unsigned ii = 0; ii < n_in; ++ii) {
                            const LocalVar& lv = sc->locals[in_ids[ii]];
                            unsigned reg = lv.known_sym_id;
                            emit_load(lv.type_id, RBP, lv.rbp_off);
                            a.mov_rr64(regs[reg], RAX);
                        }
                        a.a64_system(smccc_word);
                        for (unsigned oi = 0; oi < n_out; ++oi) {
                            const LocalVar& lv = sc->locals[out_ids[oi]];
                            unsigned reg = lv.known_sym_id;
                            if (env->types[lv.type_id].size == 4) a.mov_mr32(RBP, lv.rbp_off, regs[reg]);
                            else a.mov_mr64(RBP, lv.rbp_off, regs[reg]);
                        }
                        a.asm_barrier();
                        ++const_memo_epoch;
                        cur = saved_cur;
                        return;
                    }
                    err_code = -102;
                    cur = saved_cur;
                    return;
                }
                if (target) {
                    // One fixed 64-bit input, no outputs. Require LR and
                    // memory, and allow only caller-saved scratch clobbers.
                    int id = cur.match(TK_COLON) && cur.match(TK_COLON) ? local_reg(false, false) : -1;
                    unsigned reg = id<0 ? 0 : sc->locals[id].known_sym_id;
                    bool ok = reg>=19 && reg<=23 && env->types[sc->locals[id].type_id].size==8 &&
                              cur.match(TK_COLON);
                    bool memory=false, lr=false;
                    while (ok) {
                        char name[16];
                        unsigned n=decode_strs(name,sizeof(name));
                        if (dev_streq_cstr(name,n,"memory")) memory=true;
                        else if (dev_streq_cstr(name,n,"x30") || dev_streq_cstr(name,n,"lr")) lr=true;
                        else if (!dev_streq_cstr(name,n,"cc") && a64_xreg(name,n)>17) ok=false;
                        if (!cur.match(TK_COMMA)) break;
                    }
                    unsigned start=first+target;
                    int sid = ok && memory && lr && cur.pos==asm_end ?
                        a64_call_target(tpl+start,tpl_len-start) : -1;
                    if (sid>=0) {
                        const uint8_t regs[] = {RBX,R12,R13,R14,R15};
                        a.asm_barrier(1u << (reg-19));
                        // Preserve the expression stack even inside a GNU
                        // statement expression with an outstanding push.
                        a.mov_rr64(R11,RSP);
                        a.sub_ri64(RSP,16);
                        a.and_ri64(RSP,-16);
                        a.mov_mr64(RSP,0,R11);
                        a.mov_rm64(regs[reg-19],RBP,sc->locals[id].rbp_off);
                        a.call_sym((uint32_t)sid);
                        a.mov_rm64(RSP,RSP,0);
                    } else err_code=-102;
                    cur=saved_cur;
                    return;
                }
                // Linux syscall ABI. Only accept explicitly bound local
                // operands, one x0 output and the memory clobber.
                int dst = cur.match(TK_COLON) ? local_reg(true, false) : -1;
                bool ok = dst >= 0 && sc->locals[dst].known_sym_id == 0 && cur.match(TK_COLON);
                unsigned mask = 0;
                const uint8_t regs[] = {RDI, RSI, RDX, RCX, R8, R9, 16, 17, RAX};
                while (ok) {
                    int id = local_reg(false, false);
                    if (id < 0) { ok = false; break; }
                    const LocalVar& lv = sc->locals[id];
                    unsigned reg = lv.known_sym_id;
                    if (reg > 8 || (mask & (1u << reg))) { ok = false; break; }
                    mask |= 1u << reg;
                    if (env->types[lv.type_id].size == 4) a.mov_rm32(regs[reg], RBP, lv.rbp_off);
                    else a.mov_rm64(regs[reg], RBP, lv.rbp_off);
                    if (!cur.match(TK_COMMA)) break;
                }
                char clobber[16];
                if (ok && (mask & 256u) && cur.match(TK_COLON) &&
                    decode_strs(clobber, sizeof(clobber)) == 6 && dev_streq_cstr(clobber,6,"memory") &&
                    cur.pos == asm_end) {
                    a.a64_system(0xd4000001); // svc #0
                    const LocalVar& lv = sc->locals[dst];
                    if (env->types[lv.type_id].size == 4) a.mov_mr32(RBP,lv.rbp_off,RDI);
                    else a.mov_mr64(RBP,lv.rbp_off,RDI);
                    cur = saved_cur;
                    return;
                }
                err_code = -102;
                cur = saved_cur;
                return;
            }
            if (!is_goto && cur.pos == asm_end && tpl_len > 0 && tpl[0] == '.') {
                unsigned site = a64_parse_bug(*env, tpl, tpl_len);
                if (site) {
                    a.a64_system(0xd4210000, site); // brk #0x800
                    cur = saved_cur;
                    return;
                }
            }
            bool rbit32 = dev_streq_cstr(tpl,tpl_len,"rbit %w0, %w1");
            bool rbit64 = dev_streq_cstr(tpl,tpl_len,"rbit %x0, %x1");
            if (!is_goto && (rbit32 || rbit64) && cur.match(TK_COLON) &&
                decode_strs(out_c,sizeof(out_c)) == 2 && out_c[0] == '=' && out_c[1] == 'r' &&
                cur.match(TK_LPAREN)) {
                ExprVal dst = gen_addr(depth+1);
                const TypeRec& dt = env->types[dst.type_id];
                a.push(RAX);
                if (dst.is_lval && ty_is_int(dt) && dt.size == (rbit32 ? 4 : 8) &&
                    cur.match(TK_RPAREN) && cur.match(TK_COLON) &&
                    decode_strs(in_c,sizeof(in_c)) == 1 && in_c[0] == 'r' && cur.match(TK_LPAREN)) {
                    ExprVal src = gen_assign(depth+1);
                    const TypeRec& st = env->types[src.type_id];
                    if (ty_is_int(st) && st.size == dt.size && cur.match(TK_RPAREN) && cur.pos == asm_end) {
                        a.a64_system(rbit32 ? 0x5ac00108 : 0xdac00108);
                        a.pop(RCX);
                        emit_store(dst.type_id,RCX,0);
                        cur = saved_cur;
                        return;
                    }
                }
            }
            // __uaccess_mask_ptr: `bic %0, %1, %2` with `"=r"(dst) : "r"(ptr), "i"(imm)`.
            if (!is_goto && dev_streq_cstr(tpl+first, tpl_len-first, "bic %0, %1, %2") &&
                cur.match(TK_COLON) && decode_strs(out_c, sizeof(out_c)) == 2 &&
                out_c[0] == '=' && out_c[1] == 'r' && cur.match(TK_LPAREN)) {
                ExprVal dst = gen_addr(depth + 1);
                const TypeRec& dt = env->types[dst.type_id];
                a.push(RAX);
                if (dst.is_lval && !dst.bit_width && (dt.kind == TY_PTR || ty_is_int(dt)) && dt.size == 8 &&
                    cur.match(TK_RPAREN) && cur.match(TK_COLON) &&
                    decode_strs(in_c, sizeof(in_c)) == 1 && in_c[0] == 'r' && cur.match(TK_LPAREN)) {
                    ExprVal src = gen_assign(depth + 1);
                    const TypeRec& st = env->types[ty_decay(*env, src.type_id)];
                    if ((st.kind == TY_PTR || ty_is_int(st)) && st.size == 8 &&
                        cur.match(TK_RPAREN) && cur.match(TK_COMMA) &&
                        decode_strs(in_c, sizeof(in_c)) == 1 && in_c[0] == 'i' && cur.match(TK_LPAREN)) {
                        unsigned ib = cur.pos, ie = cur.ts->d_match[ib - 1];
                        int64_t imm = 0;
                        if (ib < ie && ie < asm_end && try_eval_fast_const(ib, ie, imm) == 1 && ie + 1 == asm_end) {
                            uint64_t mask = ~(uint64_t)imm;
                            if ((uint64_t)imm == (1ULL << 55)) a.a64_system(0x9248f908u); // and x8, x8, #~BIT(55)
                            else { a.mov_ri64(R11, mask); a.and_rr64(RAX, R11); }
                            a.pop(RCX);
                            emit_store(dst.type_id, RCX, 0, dst.addr_space);
                            cur = saved_cur;
                            return;
                        }
                    }
                }
                err_code = -102;
                cur = saved_cur;
                return;
            }
            // Linux arm64 _THIS_IP_: `adr %0, .` with `"=r" (__ip)`.
            if (!is_goto && dev_streq_cstr(tpl+first, tpl_len-first, "adr %0, .") &&
                cur.match(TK_COLON) && decode_strs(out_c, sizeof(out_c)) == 2 &&
                out_c[0] == '=' && out_c[1] == 'r' && cur.match(TK_LPAREN)) {
                ExprVal dst = gen_addr(depth + 1);
                const TypeRec& dt = env->types[dst.type_id];
                if (dst.is_lval && !dst.bit_width && (ty_is_int(dt) || dt.kind == TY_PTR) && dt.size == 8 &&
                    cur.match(TK_RPAREN) && cur.pos == asm_end) {
                    a.mov_rr64(RCX, RAX);
                    a.a64_system(0x10000008u); // adr x8, .
                    emit_store(dst.type_id, RCX, 0, dst.addr_space);
                    cur = saved_cur;
                    return;
                }
                err_code = -102;
                cur = saved_cur;
                return;
            }
            // Linux arm64 nospec barriers (arch/arm64/include/asm/barrier.h):
            //   array_index_mask_nospec, __ternary_nospec, __ternary_nospec_eq.
            if (!is_goto && first + 4 <= tpl_len && dev_streq_cstr(tpl + first, 4, "cmp ")) {
                auto match_nospec = [&](const char* a_s, const char* b_s) -> bool {
                    unsigned p = first;
                    auto tk = [&](const char* s) {
                        while (p < tpl_len && tpl[p] == ' ') ++p;
                        unsigned j = p;
                        while (*s) if (j >= tpl_len || tpl[j++] != *s++) return false;
                        p = j; return true;
                    };
                    if (!tk(a_s)) return false;
                    while (p < tpl_len && tpl[p] == ' ') ++p;
                    if (p >= tpl_len || tpl[p++] != '\n') return false;
                    if (!tk(b_s)) return false;
                    while (p < tpl_len && (tpl[p] == ' ' || tpl[p] == '\n')) ++p;
                    return p == tpl_len;
                };
                unsigned nsk = 0;
                if (match_nospec("cmp %1, %2", "sbc %0, xzr, xzr") ||
                    match_nospec("cmp  %1, %2", "sbc  %0, xzr, xzr")) nsk = 1;
                else if (match_nospec("cmp %1, #0", "csel %0, %x2, %x3, ne")) nsk = 2;
                else if (match_nospec("cmp %1, %2", "csel %0, %x3, %x4, eq")) nsk = 3;
                if (nsk) {
                    bool ok = cur.match(TK_COLON) && decode_strs(out_c, sizeof(out_c)) == 2 &&
                              out_c[0] == '=' && out_c[1] == 'r' && cur.match(TK_LPAREN);
                    ExprVal dst{};
                    if (ok) {
                        dst = gen_addr(depth + 1);
                        const TypeRec& dt = env->types[dst.type_id];
                        a.push(RAX); // &dst
                        ok = dst.is_lval && !dst.bit_width && (ty_is_int(dt) || dt.kind == TY_PTR) && dt.size == 8 &&
                             cur.match(TK_RPAREN) && cur.match(TK_COLON);
                    }
                    unsigned n_in = (nsk == 1) ? 2u : (nsk == 2) ? 3u : 4u;
                    for (unsigned ii = 0; ok && ii < n_in; ++ii) {
                        if (ii && !cur.match(TK_COMMA)) { ok = false; break; }
                        unsigned cn = decode_strs(in_c, sizeof(in_c));
                        bool c_ok = dev_streq_cstr(in_c, cn, "r") ||
                                    dev_streq_cstr(in_c, cn, "Ir") ||
                                    dev_streq_cstr(in_c, cn, "rZ");
                        if (!c_ok || !cur.match(TK_LPAREN)) { ok = false; break; }
                        ExprVal iv = gen_assign(depth + 1);
                        const TypeRec& it = env->types[ty_decay(*env, iv.type_id)];
                        if ((!ty_is_int(it) && it.kind != TY_PTR) || it.size != 8 || !cur.match(TK_RPAREN)) {
                            ok = false; break;
                        }
                        if (ii + 1 < n_in) a.push(RAX);
                    }
                    if (ok && cur.match(TK_COLON)) {
                        char cl[16];
                        unsigned cn = decode_strs(cl, sizeof(cl));
                        ok = dev_streq_cstr(cl, cn, "cc");
                    }
                    if (ok && cur.pos == asm_end) {
                        if (nsk == 1) {
                            a.mov_rr64(RCX, RAX);       // x3 = sz
                            a.pop(RAX);                 // x8 = idx
                            a.asm_barrier();
                            a.a64_system(0xeb03011fu);  // cmp x8, x3
                            a.a64_system(0xda1f03e8u);  // sbc x8, xzr, xzr
                            a.asm_barrier();
                        } else if (nsk == 2) {
                            a.mov_rr64(R10, RAX);       // x10 = b
                            a.pop(RCX);                 // x3  = a
                            a.pop(RAX);                 // x8  = cond
                            a.asm_barrier();
                            a.a64_system(0xf100011fu);  // cmp x8, #0
                            a.a64_system(0x9a8a1068u);  // csel x8, x3, x10, ne
                            a.asm_barrier();
                        } else {
                            a.mov_rr64(R11, RAX);       // x11 = ne
                            a.pop(R10);                 // x10 = eq
                            a.pop(RCX);                 // x3  = y
                            a.pop(RAX);                 // x8  = x
                            a.asm_barrier();
                            a.a64_system(0xeb03011fu);  // cmp x8, x3
                            a.a64_system(0x9a8b0148u);  // csel x8, x10, x11, eq
                            a.asm_barrier();
                        }
                        a.pop(RCX);                     // x3 = &dst
                        emit_store(dst.type_id, RCX, 0, dst.addr_space);
                        cur = saved_cur;
                        return;
                    }
                    err_code = -102;
                    cur = saved_cur;
                    return;
                }
            }
            // Linux arm64 __tlbi(op[, arg]) templates.
            if (!is_goto && first < tpl_len && (tpl[first] == '.' || tpl[first] == 't')) {
                A64TlbiInsn tlbi = A64TlbiInsn::parse(tpl + first, tpl_len - first);
                if (tlbi.word) {
                    bool ok = true;
                    if (tlbi.has_arg) {
                        ok = cur.match(TK_COLON) && cur.match(TK_COLON);
                        unsigned n = ok ? decode_strs(in_c, sizeof(in_c)) : 0;
                        ok = ok && (dev_streq_cstr(in_c, n, "rZ") || dev_streq_cstr(in_c, n, "r")) &&
                             cur.match(TK_LPAREN);
                        if (ok) {
                            ExprVal av = gen_assign(depth + 1);
                            const TypeRec& at = env->types[av.type_id];
                            ok = (ty_is_int(at) || at.kind == TY_PTR) && cur.match(TK_RPAREN);
                        }
                    } else if (cur.kind() == TK_COLON) {
                        ok = cur.match(TK_COLON) && cur.match(TK_COLON);
                    }
                    if (ok && cur.match(TK_COLON) && cur.pos < cur.end) {
                        char cl[16];
                        unsigned cn = decode_strs(cl, sizeof(cl));
                        ok = dev_streq_cstr(cl, cn, "memory");
                    }
                    if (ok && cur.pos == asm_end) {
                        a.asm_barrier();
                        a.a64_system(tlbi.word);
                        a.asm_barrier();
                        cur = saved_cur;
                        return;
                    }
                    err_code = -102;
                    cur = saved_cur;
                    return;
                }
            }
            // Only the register operand determines the access width in
            // Linux's size-switch macros. The Q lvalue can be wider in
            // unselected branches. Evaluate both operands exactly once.
            auto matches = [&](const char* text) {
                return dev_streq_cstr(tpl+first,tpl_len-first,text);
            };
            unsigned load = matches("ldarb %w0, %1") ? 1 : matches("ldarh %w0, %1") ? 2 :
                            matches("ldar %w0, %1") ? 4 :
                            matches("ldar %0, %1") || matches("ldar %x0, %1") ? 8 : 0;
            unsigned store = matches("stlrb %w1, %0") ? 1 : matches("stlrh %w1, %0") ? 2 :
                             matches("stlr %w1, %0") ? 4 :
                             matches("stlr %1, %0") || matches("stlr %x1, %0") ? 8 : 0;
            if (!is_goto && (load || store)) {
                bool ok = cur.match(TK_COLON) && decode_strs(out_c,sizeof(out_c))==2 &&
                    out_c[0]=='=' && out_c[1]==(load ? 'r' : 'Q') && cur.match(TK_LPAREN);
                if (ok) {
                    ExprVal dst = gen_addr(depth+1);
                    const auto& dt = env->types[dst.type_id];
                    a.push(RAX);
                    ok = dst.is_lval && (!load || (dt.size==load && (ty_is_int(dt) || dt.kind==TY_PTR))) &&
                         cur.match(TK_RPAREN) && cur.match(TK_COLON);
                    unsigned n = ok ? decode_strs(in_c,sizeof(in_c)) : 0;
                    ok = ok && (load ? dev_streq_cstr(in_c,n,"Q") :
                               dev_streq_cstr(in_c,n,"rZ") || dev_streq_cstr(in_c,n,"r")) &&
                         cur.match(TK_LPAREN);
                    if (ok) {
                        ExprVal src = load ? gen_addr(depth+1) : gen_assign(depth+1);
                        const auto& st = env->types[src.type_id];
                        char clobber[16];
                        ok = (load ? src.is_lval : (ty_is_int(st) || st.kind==TY_PTR)) &&
                             cur.match(TK_RPAREN) && cur.match(TK_COLON) &&
                             decode_strs(clobber,sizeof(clobber))==6 && dev_streq_cstr(clobber,6,"memory") &&
                             cur.pos==asm_end;
                    }
                    if (ok) {
                        a.pop(RCX);
                        a.asm_barrier();
                        a.a64_atomic(store!=0,load ? load : store,false);
                        if (load) emit_store(dst.type_id,RCX,0);
                        a.asm_barrier();
                    }
                }
                if (!ok) err_code=-102;
                cur = saved_cur;
                return;
            }
            // Linux arm64 xpaclri(ptr): `[.arch <isa>\n] hint #7` with one `+r` local bound to x30/lr.
            if (!is_goto && cur.kind() == TK_COLON) {
                unsigned p = first;
                if (p + 6 <= tpl_len && dev_streq_cstr(tpl + p, 5, ".arch") && tpl[p + 5] == ' ') {
                    while (p < tpl_len && tpl[p] != '\n') ++p;
                    if (p < tpl_len) ++p;
                }
                while (p < tpl_len && (tpl[p] == ' ' || tpl[p] == '\n')) ++p;
                if (p + 5 <= tpl_len && dev_streq_cstr(tpl + p, 4, "hint") && tpl[p + 4] == ' ') {
                    p += 5;
                    while (p < tpl_len && tpl[p] == ' ') ++p;
                    if (p + 2 <= tpl_len && tpl[p] == '#' && tpl[p + 1] == '7') {
                        p += 2;
                        while (p < tpl_len && (tpl[p] == ' ' || tpl[p] == '\n')) ++p;
                        if (p == tpl_len) {
                            bool ok = cur.match(TK_COLON) && decode_strs(out_c, sizeof(out_c)) == 2 &&
                                      out_c[0] == '+' && out_c[1] == 'r' && cur.match(TK_LPAREN) &&
                                      cur.kind() == TK_IDENT;
                            int id = -1;
                            if (ok) {
                                id = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                                ++cur.pos;
                                ok = (id >= 0 && cur.match(TK_RPAREN));
                            }
                            if (ok) {
                                const LocalVar& lv = sc->locals[id];
                                const TypeRec& lt = env->types[lv.type_id];
                                ok = (!lv.kind && lv.known_kind == 5 && lv.known_sym_id == 30 &&
                                      (ty_is_int(lt) || lt.kind == TY_PTR) && lt.size == 8);
                            }
                            if (ok && cur.match(TK_COLON) && cur.pos < asm_end && cur.kind() != TK_COLON) ok = false;
                            if (ok && cur.match(TK_COLON) && cur.pos < asm_end) {
                                do {
                                    char cl[16];
                                    unsigned cn = decode_strs(cl, sizeof(cl));
                                    if (!dev_streq_cstr(cl, cn, "memory") && !dev_streq_cstr(cl, cn, "cc")) { ok = false; break; }
                                } while (cur.match(TK_COMMA));
                            }
                            if (ok && cur.pos == asm_end) {
                                const LocalVar& lv = sc->locals[id];
                                a.asm_barrier();
                                a.mov_rm64(RAX, RBP, lv.rbp_off);
                                a.a64_system(0, 0, 3);
                                a.mov_mr64(RBP, lv.rbp_off, RAX);
                                a.asm_barrier();
                                ++const_memo_epoch;
                                cur = saved_cur;
                                return;
                            }
                            err_code = -102;
                            cur = saved_cur;
                            return;
                        }
                    }
                }
                cur.pos = after_tpl;
            }
            // Linux arm64 __arm64_rndr / __arm64_rndrrs: `__mrs_s("%0", SYS_RNDR[RS]_EL0)\n cset %w1, ne`
            if (!is_goto && first < tpl_len && (tpl[first] == '.' || tpl[first] == 'm' || tpl[first] == 'M') &&
                cur.kind() == TK_COLON) {
                unsigned last_nl = tpl_len;
                for (unsigned k = tpl_len; k > first; --k) {
                    if (tpl[k - 1] == '\n') { last_nl = k - 1; break; }
                }
                if (last_nl < tpl_len) {
                    unsigned cp = last_nl + 1;
                    auto csp = [&]() { while (cp < tpl_len && tpl[cp] == ' ') ++cp; };
                    auto ctk = [&](const char* s) {
                        csp(); unsigned j = cp;
                        while (*s) if (j >= tpl_len || tpl[j++] != *s++) return false;
                        cp = j; return true;
                    };
                    if (ctk("cset ") && ctk("%w1") && ctk(",") && ctk("ne")) {
                        csp();
                        if (cp == tpl_len) {
                            unsigned plen = last_nl - first;
                            while (plen && (tpl[first + plen - 1] == ' ' || tpl[first + plen - 1] == '\n')) --plen;
                            A64SysInsn rsys = A64SysReg{tpl + first, plen, 0}.parse();
                            if ((rsys.word == 0xd53b2408u || rsys.word == 0xd53b2428u) &&
                                rsys.operand == A64SysInsn::Output) {
                                bool ok = cur.match(TK_COLON) && decode_strs(out_c, sizeof(out_c)) == 2 &&
                                          out_c[0] == '=' && out_c[1] == 'r' && cur.match(TK_LPAREN);
                                ExprVal v_lv{}, ok_lv{};
                                uint32_t v_beg = 0, v_end = 0, ok_beg = 0, ok_end = 0;
                                int32_t v_slot = 0, ok_slot = 0;
                                if (ok) {
                                    v_beg = cur.pos;
                                    v_lv = gen_addr(depth + 1);
                                    v_end = cur.pos;
                                    const TypeRec& vt = env->types[v_lv.type_id];
                                    ok = v_lv.is_lval && !v_lv.bit_width && ty_is_int(vt) && vt.size == 8 &&
                                         cur.match(TK_RPAREN) && cur.match(TK_COMMA);
                                    if (ok) {
                                        v_slot = alloc_stack(8, 8);
                                        a.mov_mr64(RBP, v_slot, RAX);
                                    }
                                }
                                if (ok) {
                                    ok = decode_strs(out_c, sizeof(out_c)) == 2 &&
                                         out_c[0] == '=' && out_c[1] == 'r' && cur.match(TK_LPAREN);
                                }
                                if (ok) {
                                    ok_beg = cur.pos;
                                    ok_lv = gen_addr(depth + 1);
                                    ok_end = cur.pos;
                                    const TypeRec& ot = env->types[ok_lv.type_id];
                                    ok = ok_lv.is_lval && !ok_lv.bit_width && ty_is_int(ot) &&
                                         (ot.size == 1 || ot.size == 4 || ot.size == 8) && cur.match(TK_RPAREN);
                                    if (ok) {
                                        ok_slot = alloc_stack(8, 8);
                                        a.mov_mr64(RBP, ok_slot, RAX);
                                    }
                                }
                                if (ok && cur.match(TK_COLON) && cur.pos < asm_end && cur.kind() != TK_COLON) ok = false;
                                if (ok && cur.match(TK_COLON) && cur.pos < asm_end) {
                                    do {
                                        char cl[16];
                                        unsigned cn = decode_strs(cl, sizeof(cl));
                                        if (!dev_streq_cstr(cl, cn, "cc") && !dev_streq_cstr(cl, cn, "memory")) { ok = false; break; }
                                    } while (cur.match(TK_COMMA));
                                }
                                if (ok && cur.pos == asm_end) {
                                    a.asm_barrier();
                                    a.a64_system(rsys.word);   // mrs x8, rndr[rs]
                                    a.a64_system(0x1a9f07eau); // cset w10, ne (captures NZCV before any store)
                                    a.asm_barrier();
                                    a.push(R10);
                                    a.mov_rm64(RCX, RBP, v_slot);
                                    emit_store(v_lv.type_id, RCX, 0, v_lv.addr_space);
                                    a.pop(RAX);
                                    a.mov_rm64(RCX, RBP, ok_slot);
                                    emit_store(ok_lv.type_id, RCX, 0, ok_lv.addr_space);
                                    if (v_beg + 1 == v_end && cur.kinds[v_beg] == TK_IDENT) {
                                        int lid = find_local(cur.vals[v_beg], cur.src + cur.offs[v_beg], cur.lens[v_beg]);
                                        if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
                                    }
                                    if (ok_beg + 1 == ok_end && cur.kinds[ok_beg] == TK_IDENT) {
                                        int lid = find_local(cur.vals[ok_beg], cur.src + cur.offs[ok_beg], cur.lens[ok_beg]);
                                        if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
                                    }
                                    ++const_memo_epoch;
                                    cur = saved_cur;
                                    return;
                                }
                                err_code = -102;
                                cur = saved_cur;
                                return;
                            }
                        }
                    }
                }
                cur.pos = after_tpl;
            }
            // Resolve the complete template before evaluating operands, which
            // can themselves contain inline asm and reuse the template buffer.
            A64SysInsn sys{};
            if (!is_goto && first<tpl_len &&
                (tpl[first]=='m' || tpl[first]=='M' || tpl[first]=='s' || tpl[first]=='S' || tpl[first]=='.'))
                sys=A64SysReg{tpl+first,tpl_len-first,0}.parse();
            if (sys.word && sys.operand!=A64SysInsn::None) {
                bool read=sys.operand==A64SysInsn::Output;
                bool ok=cur.match(TK_COLON) && (read || cur.match(TK_COLON));
                unsigned n=ok ? decode_strs(in_c,sizeof(in_c)) : 0;
                ok=ok && (read ? dev_streq_cstr(in_c,n,"=r") :
                           dev_streq_cstr(in_c,n,"r") || dev_streq_cstr(in_c,n,"rZ")) &&
                   cur.match(TK_LPAREN);
                if (ok) {
                    ExprVal value=read ? gen_addr(depth+1) : gen_assign(depth+1);
                    const TypeRec& t=env->types[value.type_id];
                    ok=ty_is_int(t) && (t.size==8 || (read && t.size==4)) &&
                       (!read || (value.is_lval && !value.bit_width)) && cur.match(TK_RPAREN);
                    if (ok && cur.match(TK_COLON)) {
                        char clobber[16];
                        ok=(!read || cur.match(TK_COLON)) &&
                           decode_strs(clobber,sizeof(clobber))==6 && dev_streq_cstr(clobber,6,"memory");
                    }
                    ok=ok && cur.pos==asm_end;
                    if (ok) {
                        if (read) a.mov_rr64(RCX,RAX);
                        a.a64_system(sys.word);
                        if (read) emit_store(value.type_id,RCX,0,value.addr_space);
                    }
                }
                if (!ok) err_code=-102;
                cur=saved_cur;
                return;
            }
            unsigned raw_str = matches("strb %w0, %1") ? 1 : matches("strh %w0, %1") ? 2 :
                               matches("str %w0, %1") ? 4 :
                               matches("str %x0, %1") || matches("str %0, %1") ? 8 : 0;
            if (!is_goto && raw_str) {
                bool ok = cur.match(TK_COLON) && cur.match(TK_COLON);
                unsigned n = ok ? decode_strs(in_c, sizeof(in_c)) : 0;
                ok = ok && (dev_streq_cstr(in_c, n, "rZ") || dev_streq_cstr(in_c, n, "r")) && cur.match(TK_LPAREN);
                if (ok) {
                    ExprVal val = gen_assign(depth + 1);
                    const auto& vt = env->types[ty_decay(*env, val.type_id)];
                    a.push(RAX);
                    ok = (ty_is_int(vt) || vt.kind == TY_PTR) && (raw_str < 8 || vt.size == 8) &&
                         cur.match(TK_RPAREN) && cur.match(TK_COMMA);
                    unsigned m = ok ? decode_strs(out_c, sizeof(out_c)) : 0;
                    ok = ok && (dev_streq_cstr(out_c, m, "Qo") || dev_streq_cstr(out_c, m, "Q")) && cur.match(TK_LPAREN);
                    if (ok) {
                        ExprVal mem = gen_addr(depth + 1);
                        ok = mem.is_lval && !mem.bit_width && !mem.addr_space && cur.match(TK_RPAREN);
                        if (ok && cur.match(TK_COLON)) {
                            char cl[16];
                            unsigned cn = decode_strs(cl, sizeof(cl));
                            ok = dev_streq_cstr(cl, cn, "memory");
                        }
                        ok = ok && cur.pos == asm_end;
                    }
                    if (ok) {
                        unsigned size = raw_str == 8 ? 3u : raw_str == 4 ? 2u : raw_str == 2 ? 1u : 0u;
                        a.mov_rr64(RCX, RAX); // x3 = ptr
                        a.pop(RAX);           // x8 = val
                        a.asm_barrier();
                        a.a64_system((size << 30) | 0x39000068u); // str[b|h] w8/x8, [x3]
                        a.asm_barrier();
                    }
                }
                if (!ok) err_code = -102;
                cur = saved_cur;
                return;
            }
            if (!is_goto && (matches("eor %0, %1, %1\ncbnz %0, .") || matches("eor  %0, %1, %1\ncbnz %0, ."))) {
                bool ok = cur.match(TK_COLON) && decode_strs(out_c, sizeof(out_c)) == 2 &&
                          out_c[0] == '=' && out_c[1] == 'r' && cur.match(TK_LPAREN);
                if (ok) {
                    ExprVal dst = gen_addr(depth + 1);
                    const auto& dt = env->types[dst.type_id];
                    a.push(RAX);
                    ok = dst.is_lval && ty_is_int(dt) && dt.size == 8 &&
                         cur.match(TK_RPAREN) && cur.match(TK_COLON) &&
                         decode_strs(in_c, sizeof(in_c)) == 1 && in_c[0] == 'r' && cur.match(TK_LPAREN);
                    if (ok) {
                        ExprVal src = gen_assign(depth + 1);
                        const auto& st = env->types[src.type_id];
                        char cl[16];
                        ok = ty_is_int(st) && st.size == 8 && cur.match(TK_RPAREN) && cur.match(TK_COLON) &&
                             decode_strs(cl, sizeof(cl)) == 6 && dev_streq_cstr(cl, 6, "memory") &&
                             cur.pos == asm_end;
                    }
                    if (ok) {
                        a.asm_barrier();
                        a.a64_system(0xca080108u); // eor x8, x8, x8
                        a.a64_system(0xb5000008u); // cbnz x8, .
                        a.asm_barrier();
                        a.pop(RCX);
                        emit_store(dst.type_id, RCX, 0, dst.addr_space);
                    }
                }
                if (!ok) err_code = -102;
                cur = saved_cur;
                return;
            }
            // Linux arch_counter_enforce_ordering(val):
            //   eor %0, %1, %1; add %0, sp, %0; ldr xzr, [%0]
            if (!is_goto) {
                auto match_counter_ord = [&]() -> bool {
                    unsigned p = 0;
                    auto sp = [&]() { while (p < tpl_len && tpl[p] == ' ') ++p; };
                    auto tok = [&](const char* s) -> bool {
                        sp();
                        unsigned j = p;
                        while (*s) if (j >= tpl_len || tpl[j++] != *s++) return false;
                        p = j;
                        return true;
                    };
                    auto eol = [&]() -> bool {
                        sp();
                        if (p < tpl_len && tpl[p] == '\n') { ++p; return true; }
                        return false;
                    };
                    if (!tok("eor") || !tok("%0") || !tok(",") || !tok("%1") || !tok(",") || !tok("%1") || !eol())
                        return false;
                    if (!tok("add") || !tok("%0") || !tok(",") || !tok("sp") || !tok(",") || !tok("%0") || !eol())
                        return false;
                    if (!tok("ldr") || !tok("xzr") || !tok(",") || !tok("[") || !tok("%0") || !tok("]"))
                        return false;
                    sp();
                    return p == tpl_len;
                };
                if (match_counter_ord()) {
                    bool ok = cur.match(TK_COLON) && decode_strs(out_c, sizeof(out_c)) == 2 &&
                              out_c[0] == '=' && out_c[1] == 'r' && cur.match(TK_LPAREN);
                    if (ok) {
                        ExprVal dst = gen_addr(depth + 1);
                        const auto& dt = env->types[dst.type_id];
                        a.push(RAX);
                        ok = dst.is_lval && !dst.bit_width && ty_is_int(dt) && dt.size == 8 &&
                             cur.match(TK_RPAREN) && cur.match(TK_COLON) &&
                             decode_strs(in_c, sizeof(in_c)) == 1 && in_c[0] == 'r' && cur.match(TK_LPAREN);
                        if (ok) {
                            ExprVal src = gen_assign(depth + 1);
                            const auto& st = env->types[src.type_id];
                            ok = ty_is_int(st) && st.size == 8 && cur.match(TK_RPAREN);
                            if (ok && cur.match(TK_COLON) && cur.pos < asm_end) {
                                char cl[16];
                                ok = decode_strs(cl, sizeof(cl)) == 6 && dev_streq_cstr(cl, 6, "memory");
                            }
                            ok = ok && cur.pos == asm_end;
                        }
                        if (ok) {
                            a.asm_barrier();
                            a.a64_system(0xca080108u); // eor x8, x8, x8
                            a.a64_system(0x8b2863e8u); // add x8, sp, x8
                            a.a64_system(0xf940011fu); // ldr xzr, [x8]
                            a.asm_barrier();
                            a.pop(RCX);
                            emit_store(dst.type_id, RCX, 0, dst.addr_space);
                            ++const_memo_epoch;
                        }
                    }
                    if (!ok) err_code = -102;
                    cur = saved_cur;
                    return;
                }
            }
            // Linux arm64 nops(N): `.rept N\nnop\n.endr` (arch/arm64/include/asm/barrier.h).
            if (!is_goto && first + 5 <= tpl_len && dev_streq_cstr(tpl + first, 5, ".rept")) {
                unsigned p = first + 5;
                auto sp = [&]() { while (p < tpl_len && tpl[p] == ' ') ++p; };
                auto eol = [&]() { sp(); if (p < tpl_len && tpl[p] == '\n') { ++p; return true; } return false; };
                auto tk = [&](const char* s) {
                    sp(); unsigned j = p;
                    while (*s) if (j >= tpl_len || tpl[j++] != *s++) return false;
                    p = j; return true;
                };
                if (p < tpl_len && tpl[p] == ' ') {
                    sp();
                    unsigned ns = p;
                    while (p < tpl_len && tpl[p] != '\n') ++p;
                    const char* nexpr = tpl + ns; unsigned nlen = p - ns;
                    a64_trim_span(nexpr, nlen);
                    uint32_t cnt = 0;
                    if (eol() && tk("nop") && eol() && tk(".endr")) {
                        while (p < tpl_len && (tpl[p] == ' ' || tpl[p] == '\n')) ++p;
                        if (p == tpl_len && a64_eval_u32_expr(nexpr, nlen, cnt) && cnt <= 1024u) {
                            bool ok = true, mem_clob = false;
                            if (cur.kind() == TK_COLON) {
                                ok = cur.match(TK_COLON) && cur.match(TK_COLON);
                                if (ok && cur.match(TK_COLON) && cur.pos < asm_end) {
                                    char cl[16];
                                    unsigned cn = decode_strs(cl, sizeof(cl));
                                    ok = dev_streq_cstr(cl, cn, "memory");
                                    mem_clob = ok;
                                }
                            }
                            if (ok && cur.pos == asm_end) {
                                if (mem_clob) a.asm_barrier();
                                for (uint32_t k = 0; k < cnt; ++k) a.a64_system(0xd503201fu);
                                if (mem_clob) a.asm_barrier();
                                cur = saved_cur;
                                return;
                            }
                            err_code = -102;
                            cur = saved_cur;
                            return;
                        }
                    }
                }
                cur.pos = after_tpl;
            }
            // Apple PMGR 64B cache-line MMIO poll loop (`drivers/soc/apple/apple-pmgr-misc.c`):
            //   .balign 64; ldr %w0, [%2]; bfi %w0, %w3, #0, #4; dsb sy; isb; str %w0, [%2];
            //   1:; ldr %w0, [%2]; tbz %w0, #31, 2f; subs %1, %1, #1; b.ne 1b; 2:; dsb sy
            if (!is_goto && first + 10 <= tpl_len && dev_streq_cstr(tpl + first, 7, ".balign")) {
                auto match_pmgr = [&]() -> bool {
                    unsigned p = first;
                    auto sp = [&]() { while (p < tpl_len && tpl[p] == ' ') ++p; };
                    auto tk = [&](const char* s) {
                        sp(); unsigned j = p;
                        while (*s) if (j >= tpl_len || tpl[j++] != *s++) return false;
                        p = j; return true;
                    };
                    auto eol = [&]() { sp(); if (p < tpl_len && tpl[p] == '\n') { ++p; return true; } return false; };
                    if (!tk(".balign") || !tk("64") || !eol()) return false;
                    if (!tk("ldr") || !tk("%w0") || !tk(",") || !tk("[") || !tk("%2") || !tk("]") || !eol()) return false;
                    if (!tk("bfi") || !tk("%w0") || !tk(",") || !tk("%w3") || !tk(",") || !tk("#0") || !tk(",") || !tk("#4") || !eol()) return false;
                    if (!tk("dsb") || !tk("sy") || !eol()) return false;
                    if (!tk("isb") || !eol()) return false;
                    if (!tk("str") || !tk("%w0") || !tk(",") || !tk("[") || !tk("%2") || !tk("]") || !eol()) return false;
                    if (!tk("1:") || !eol()) return false;
                    if (!tk("ldr") || !tk("%w0") || !tk(",") || !tk("[") || !tk("%2") || !tk("]") || !eol()) return false;
                    if (!tk("tbz") || !tk("%w0") || !tk(",") || !tk("#31") || !tk(",") || !tk("2f") || !eol()) return false;
                    if (!tk("subs") || !tk("%1") || !tk(",") || !tk("%1") || !tk(",") || !tk("#1") || !eol()) return false;
                    if (!tk("b.ne") || !tk("1b") || !eol()) return false;
                    if (!tk("2:") || !eol()) return false;
                    if (!tk("dsb") || !tk("sy")) return false;
                    while (p < tpl_len && (tpl[p] == ' ' || tpl[p] == '\n')) ++p;
                    return p == tpl_len;
                };
                if (match_pmgr()) {
                    bool ok = cur.match(TK_COLON);
                    unsigned n0 = ok ? decode_strs(out_c, sizeof(out_c)) : 0;
                    ok = ok && (dev_streq_cstr(out_c, n0, "=&r") || dev_streq_cstr(out_c, n0, "=r")) && cur.match(TK_LPAREN);
                    uint32_t val_id_tok = cur.pos, val_end_tok = 0;
                    ExprVal val_lv{}, cnt_lv{};
                    if (ok) {
                        val_lv = gen_addr(depth + 1);
                        const TypeRec& vt = env->types[val_lv.type_id];
                        ok = val_lv.is_lval && !val_lv.bit_width && ty_is_int(vt) && vt.size == 4 &&
                             cur.match(TK_RPAREN);
                        val_end_tok = cur.pos;
                        ok = ok && cur.match(TK_COMMA);
                    }
                    if (ok) a.push(RAX); // stack: [&val]
                    unsigned n1 = ok ? decode_strs(out_c, sizeof(out_c)) : 0;
                    ok = ok && dev_streq_cstr(out_c, n1, "+r") && cur.match(TK_LPAREN);
                    uint32_t cnt_id_tok = cur.pos, cnt_end_tok = 0;
                    if (ok) {
                        cnt_lv = gen_addr(depth + 1);
                        const TypeRec& ct = env->types[cnt_lv.type_id];
                        ok = cnt_lv.is_lval && !cnt_lv.bit_width && ty_is_int(ct) && ct.size == 8 &&
                             cur.match(TK_RPAREN);
                        cnt_end_tok = cur.pos;
                        ok = ok && cur.match(TK_COLON);
                    }
                    if (ok) {
                        a.push(RAX); // stack: [&val, &cnt]
                        emit_load(cnt_lv.type_id, RAX, 0, cnt_lv.addr_space);
                        a.push(RAX); // stack: [&val, &cnt, cnt_val]
                    }
                    unsigned n2 = ok ? decode_strs(in_c, sizeof(in_c)) : 0;
                    ok = ok && dev_streq_cstr(in_c, n2, "r") && cur.match(TK_LPAREN);
                    if (ok) {
                        ExprVal reg_v = gen_assign(depth + 1);
                        const TypeRec& rt = env->types[ty_decay(*env, reg_v.type_id)];
                        ok = (rt.kind == TY_PTR || (ty_is_int(rt) && rt.size == 8)) &&
                             cur.match(TK_RPAREN) && cur.match(TK_COMMA);
                    }
                    if (ok) a.push(RAX); // stack: [&val, &cnt, cnt_val, reg]
                    unsigned n3 = ok ? decode_strs(in_c, sizeof(in_c)) : 0;
                    ok = ok && dev_streq_cstr(in_c, n3, "r") && cur.match(TK_LPAREN);
                    if (ok) {
                        ExprVal st_v = gen_assign(depth + 1);
                        const TypeRec& st = env->types[ty_decay(*env, st_v.type_id)];
                        ok = ty_is_int(st) && st.size <= 8 && cur.match(TK_RPAREN);
                    }
                    if (ok && cur.match(TK_COLON)) {
                        do {
                            char cl[16];
                            unsigned cn = decode_strs(cl, sizeof(cl));
                            if (!dev_streq_cstr(cl, cn, "memory") && !dev_streq_cstr(cl, cn, "cc")) { ok = false; break; }
                        } while (cur.match(TK_COMMA));
                    }
                    if (ok && cur.pos == asm_end) {
                        // w8(RAX)=val, x11(R11)=cnt, x3(RCX)=reg, w10(R10)=state
                        a.mov_rr64(R10, RAX);
                        a.pop(RCX); // reg
                        a.pop(R11); // cnt_val
                        a.asm_barrier();
                        a.a64_align(64);
                        a.a64_system(0xb9400068u); // ldr w8, [x3]
                        a.a64_system(0x33000d48u); // bfi w8, w10, #0, #4
                        a.a64_system(0xd5033f9fu); // dsb sy
                        a.a64_system(0xd5033fdfu); // isb
                        a.a64_system(0xb9000068u); // str w8, [x3]
                        a.a64_system(0xb9400068u); // 1: ldr w8, [x3]
                        a.a64_system(0x36f80068u); // tbz w8, #31, 2f
                        a.a64_system(0xf100056bu); // subs x11, x11, #1
                        a.a64_system(0x54ffffa1u); // b.ne 1b
                        a.a64_system(0xd5033f9fu); // 2: dsb sy
                        a.asm_barrier();
                        a.pop(RCX); // &cnt
                        a.push(RAX); // save val
                        a.mov_rr64(RAX, R11);
                        emit_store(cnt_lv.type_id, RCX, 0, cnt_lv.addr_space);
                        a.pop(RAX); // restore val
                        a.pop(RCX); // &val
                        emit_store(val_lv.type_id, RCX, 0, val_lv.addr_space);
                        if (val_id_tok + 2 == val_end_tok && cur.kinds[val_id_tok] == TK_IDENT) {
                            int id = find_local(cur.vals[val_id_tok], cur.src + cur.offs[val_id_tok], cur.lens[val_id_tok]);
                            if (id >= 0 && sc->locals[id].known_kind <= 2) sc->locals[id].known_kind = 0;
                        }
                        if (cnt_id_tok + 2 == cnt_end_tok && cur.kinds[cnt_id_tok] == TK_IDENT) {
                            int id = find_local(cur.vals[cnt_id_tok], cur.src + cur.offs[cnt_id_tok], cur.lens[cnt_id_tok]);
                            if (id >= 0 && sc->locals[id].known_kind <= 2) sc->locals[id].known_kind = 0;
                        }
                        ++const_memo_epoch;
                        cur = saved_cur;
                        return;
                    }
                    err_code = -102;
                    cur = saved_cur;
                    return;
                }
                cur.pos = after_tpl;
            }
            // Apple T6000/T81xx deep WFI arming sequence (`drivers/soc/apple/sleep-t6000.h`):
            // disables D-cache, cleans/invalidates L1 by set/way, programs ACC/CYC sysregs,
            // and spins in WFI with wake-mask write.
            if (!is_goto && first + 16 <= tpl_len && dev_streq_cstr(tpl + first, 4, "msr ") && cur.kind() == TK_COLON) {
                auto match_t6000_wfi = [&]() -> bool {
                    unsigned p = first;
                    auto sp = [&]() { while (p < tpl_len && tpl[p] == ' ') ++p; };
                    auto tk = [&](const char* s) {
                        sp(); unsigned j = p;
                        while (*s) if (j >= tpl_len || tpl[j++] != *s++) return false;
                        p = j; return true;
                    };
                    auto eol = [&]() { sp(); if (p < tpl_len && tpl[p] == '\n') { ++p; return true; } return false; };
                    if (!tk("msr") || !tk("daifset") || !tk(",") || !tk("#0xf") || !eol()) return false;
                    if (!tk("mrs") || !tk("x3") || !tk(",") || !tk("sctlr_el1") || !eol()) return false;
                    if (!tk("bic") || !tk("x3") || !tk(",") || !tk("x3") || !tk(",") || !tk("%[cbit]") || !eol()) return false;
                    if (!tk("msr") || !tk("sctlr_el1") || !tk(",") || !tk("x3") || !eol()) return false;
                    if (!tk("isb") || !eol()) return false;
                    if (!tk("msr") || !tk("csselr_el1") || !tk(",") || !tk("xzr") || !eol()) return false;
                    if (!tk("isb") || !eol()) return false;
                    if (!tk("mrs") || !tk("x3") || !tk(",") || !tk("ccsidr_el1") || !eol()) return false;
                    if (!tk("and") || !tk("x4") || !tk(",") || !tk("x3") || !tk(",") || !tk("#7") || !eol()) return false;
                    if (!tk("add") || !tk("x4") || !tk(",") || !tk("x4") || !tk(",") || !tk("#4") || !eol()) return false;
                    if (!tk("ubfx") || !tk("x5") || !tk(",") || !tk("x3") || !tk(",") || !tk("#3") || !tk(",") || !tk("#10") || !eol()) return false;
                    if (!tk("ubfx") || !tk("x6") || !tk(",") || !tk("x3") || !tk(",") || !tk("#13") || !tk(",") || !tk("#15") || !eol()) return false;
                    if (!tk("clz") || !tk("w7") || !tk(",") || !tk("w5") || !eol()) return false;
                    if (!tk("1:") || !eol()) return false;
                    if (!tk("mov") || !tk("x8") || !tk(",") || !tk("x6") || !eol()) return false;
                    if (!tk("2:") || !eol()) return false;
                    if (!tk("lsl") || !tk("x9") || !tk(",") || !tk("x5") || !tk(",") || !tk("x7") || !eol()) return false;
                    if (!tk("lsl") || !tk("x10") || !tk(",") || !tk("x8") || !tk(",") || !tk("x4") || !eol()) return false;
                    if (!tk("orr") || !tk("x9") || !tk(",") || !tk("x9") || !tk(",") || !tk("x10") || !eol()) return false;
                    if (!tk("dc") || !tk("cisw") || !tk(",") || !tk("x9") || !eol()) return false;
                    if (!tk("subs") || !tk("x8") || !tk(",") || !tk("x8") || !tk(",") || !tk("#1") || !eol()) return false;
                    if (!tk("b.ge") || !tk("2b") || !eol()) return false;
                    if (!tk("subs") || !tk("x5") || !tk(",") || !tk("x5") || !tk(",") || !tk("#1") || !eol()) return false;
                    if (!tk("b.ge") || !tk("1b") || !eol()) return false;
                    if (!tk("dsb") || !tk("sy") || !eol()) return false;
                    if (!tk("isb") || !eol()) return false;
                    if (!tk("msr") || !tk("cntp_ctl_el0") || !tk(",") || !tk("xzr") || !eol()) return false;
                    if (!tk("msr") || !tk("cntv_ctl_el0") || !tk(",") || !tk("xzr") || !eol()) return false;
                    if (!tk("msr") || !tk("s3_1_c15_c0_0") || !tk(",") || !tk("xzr") || !eol()) return false;
                    if (!tk("msr") || !tk("s3_5_c15_c6_0") || !tk(",") || !tk("%[acc]") || !eol()) return false;
                    if (!tk("msr") || !tk("s3_5_c15_c5_0") || !tk(",") || !tk("%[cyc]") || !eol()) return false;
                    if (!tk("isb") || !eol()) return false;
                    if (!tk("mov") || !tk("x3") || !tk(",") || !tk("#1") || !eol()) return false;
                    if (!tk("3:") || !eol()) return false;
                    if (!tk("dsb") || !tk("sy") || !eol()) return false;
                    if (!tk("isb") || !eol()) return false;
                    if (!tk("wfi") || !eol()) return false;
                    if (!tk("msr") || !tk("s3_5_c15_c1_1") || !tk(",") || !tk("x3") || !eol()) return false;
                    if (!tk("b") || !tk("3b")) return false;
                    while (p < tpl_len && (tpl[p] == ' ' || tpl[p] == '\n')) ++p;
                    return p == tpl_len;
                };
                if (match_t6000_wfi()) {
                    bool ok = cur.match(TK_COLON) && cur.match(TK_COLON);
                    auto match_named = [&](const char* nm) -> bool {
                        if (!cur.match(TK_LBRACK) || cur.kind() != TK_IDENT) return false;
                        bool eq = dev_streq_cstr(cur.tok_str(), cur.tok_len(), nm);
                        ++cur.pos;
                        return eq && cur.match(TK_RBRACK);
                    };
                    uint32_t bic_bm = 0;
                    ok = ok && match_named("cbit");
                    unsigned nc = ok ? decode_strs(in_c, sizeof(in_c)) : 0;
                    ok = ok && dev_streq_cstr(in_c, nc, "i") && cur.match(TK_LPAREN);
                    if (ok) {
                        unsigned begin = cur.pos;
                        unsigned end = (begin > 0 && cur.ts->d_match[begin - 1] != UINT32_MAX) ? cur.ts->d_match[begin - 1] : begin;
                        int64_t cval = 0;
                        ok = begin < end && end < asm_end;
                        if (ok) {
                            int fc = try_eval_fast_const(begin, end, cval);
                            if (fc != 1) {
                                TokCursor cc{cur.ts, begin, end};
                                ConstEval cev{cc, *env, 0, nullptr};
                                cval = cev.eval_required();
                                ok = !cev.failed && cc.pos == end;
                            }
                            if (ok) ok = a64_encode_bitmask64(~(uint64_t)cval, bic_bm);
                            cur.pos = end + 1;
                        }
                        ok = ok && cur.match(TK_COMMA);
                    }
                    int32_t acc_slot = 0, cyc_slot = 0;
                    ok = ok && match_named("acc");
                    unsigned na = ok ? decode_strs(in_c, sizeof(in_c)) : 0;
                    ok = ok && (dev_streq_cstr(in_c, na, "r") || dev_streq_cstr(in_c, na, "rZ")) && cur.match(TK_LPAREN);
                    if (ok) {
                        ExprVal av = gen_assign(depth + 1);
                        const TypeRec& at = env->types[ty_decay(*env, av.type_id)];
                        ok = (ty_is_int(at) || at.kind == TY_PTR) && cur.match(TK_RPAREN) && cur.match(TK_COMMA);
                        if (ok) {
                            acc_slot = alloc_stack(8, 8);
                            a.mov_mr64(RBP, acc_slot, RAX);
                        }
                    }
                    ok = ok && match_named("cyc");
                    unsigned ny = ok ? decode_strs(in_c, sizeof(in_c)) : 0;
                    ok = ok && (dev_streq_cstr(in_c, ny, "r") || dev_streq_cstr(in_c, ny, "rZ")) && cur.match(TK_LPAREN);
                    if (ok) {
                        ExprVal yv = gen_assign(depth + 1);
                        const TypeRec& yt = env->types[ty_decay(*env, yv.type_id)];
                        ok = (ty_is_int(yt) || yt.kind == TY_PTR) && cur.match(TK_RPAREN);
                        if (ok) {
                            cyc_slot = alloc_stack(8, 8);
                            a.mov_mr64(RBP, cyc_slot, RAX);
                        }
                    }
                    if (ok && cur.match(TK_COLON) && cur.pos < asm_end) {
                        do {
                            char cl[16];
                            unsigned cn = decode_strs(cl, sizeof(cl));
                            bool allowed = dev_streq_cstr(cl, cn, "memory") || dev_streq_cstr(cl, cn, "cc") ||
                                           (cn == 2 && cl[0] == 'x' && cl[1] >= '3' && cl[1] <= '9') ||
                                           dev_streq_cstr(cl, cn, "x10");
                            if (!allowed) { ok = false; break; }
                        } while (cur.match(TK_COMMA));
                    }
                    if (ok && cur.pos == asm_end) {
                        a.asm_barrier();
                        a.mov_rm64(RDI, RBP, acc_slot); // x0 = acc
                        a.mov_rm64(RSI, RBP, cyc_slot); // x1 = cyc
                        a.a64_system(0xd5034fdfu); // msr daifset, #0xf
                        a.a64_system(0xd5381003u); // mrs x3, sctlr_el1
                        a.a64_system(0x92000063u | (bic_bm << 10)); // and x3, x3, #~cbit
                        a.a64_system(0xd5181003u); // msr sctlr_el1, x3
                        a.a64_system(0xd5033fdfu); // isb
                        a.a64_system(0xd51a001fu); // msr csselr_el1, xzr
                        a.a64_system(0xd5033fdfu); // isb
                        a.a64_system(0xd5390003u); // mrs x3, ccsidr_el1
                        a.a64_system(0x92400864u); // and x4, x3, #7
                        a.a64_system(0x91001084u); // add x4, x4, #4
                        a.a64_system(0xd3433065u); // ubfx x5, x3, #3, #10
                        a.a64_system(0xd34d6c66u); // ubfx x6, x3, #13, #15
                        a.a64_system(0x5ac010a7u); // clz w7, w5
                        a.a64_system(0xaa0603e8u); // 1: mov x8, x6
                        a.a64_system(0x9ac720a9u); // 2: lsl x9, x5, x7
                        a.a64_system(0x9ac4210au); // lsl x10, x8, x4
                        a.a64_system(0xaa0a0129u); // orr x9, x9, x10
                        a.a64_system(0xd5087e49u); // dc cisw, x9
                        a.a64_system(0xf1000508u); // subs x8, x8, #1
                        a.a64_system(0x54ffff6au); // b.ge 2b
                        a.a64_system(0xf10004a5u); // subs x5, x5, #1
                        a.a64_system(0x54ffff0au); // b.ge 1b
                        a.a64_system(0xd5033f9fu); // dsb sy
                        a.a64_system(0xd5033fdfu); // isb
                        a.a64_system(0xd51be23fu); // msr cntp_ctl_el0, xzr
                        a.a64_system(0xd51be33fu); // msr cntv_ctl_el0, xzr
                        a.a64_system(0xd519f01fu); // msr s3_1_c15_c0_0, xzr
                        a.a64_system(0xd51df600u); // msr s3_5_c15_c6_0, x0
                        a.a64_system(0xd51df501u); // msr s3_5_c15_c5_0, x1
                        a.a64_system(0xd5033fdfu); // isb
                        a.a64_system(0xd2800023u); // mov x3, #1
                        a.a64_system(0xd5033f9fu); // 3: dsb sy
                        a.a64_system(0xd5033fdfu); // isb
                        a.a64_system(0xd503207fu); // wfi
                        a.a64_system(0xd51df123u); // msr s3_5_c15_c1_1, x3
                        a.a64_system(0x17fffffcu); // b 3b
                        a.asm_barrier();
                        ++const_memo_epoch;
                        cur = saved_cur;
                        return;
                    }
                    err_code = -102;
                    cur = saved_cur;
                    return;
                }
                cur.pos = after_tpl;
            }
            // Apple T6030/T8103/T8112/T8122 register-only set/way D-cache clean across all levels
            // (`drivers/soc/apple/sleep-{t6030,t8103,t8112,t8122}.h`): 11 `=&r` scratch outputs,
            // 0 inputs, `"cc", "memory"` clobbers, zero stack writes during the clean loop.
            if (!is_goto && first + 16 <= tpl_len && dev_streq_cstr(tpl + first, 6, "dsb sy") && cur.kind() == TK_COLON) {
                auto match_dcache_clean = [&]() -> bool {
                    unsigned p = first;
                    auto sp = [&]() { while (p < tpl_len && tpl[p] == ' ') ++p; };
                    auto tk = [&](const char* s) {
                        sp(); unsigned j = p;
                        while (*s) if (j >= tpl_len || tpl[j++] != *s++) return false;
                        p = j; return true;
                    };
                    auto eol = [&]() { sp(); if (p < tpl_len && tpl[p] == '\n') { ++p; return true; } return false; };
                    if (!tk("dsb") || !tk("sy") || !eol()) return false;
                    if (!tk("mrs") || !tk("%[clidr]") || !tk(",") || !tk("clidr_el1") || !eol()) return false;
                    if (!tk("mrs") || !tk("%[ccidx]") || !tk(",") || !tk("id_aa64mmfr2_el1") || !eol()) return false;
                    if (!tk("ubfx") || !tk("%[ccidx]") || !tk(",") || !tk("%[ccidx]") || !tk(",") || !tk("#20") || !tk(",") || !tk("#4") || !eol()) return false;
                    if (!tk("mov") || !tk("%[lvl]") || !tk(",") || !tk("#0") || !eol()) return false;
                    if (!tk("1:") || !eol()) return false;
                    if (!tk("cmp") || !tk("%[lvl]") || !tk(",") || !tk("#7") || !eol()) return false;
                    if (!tk("b.hs") || !tk("5f") || !eol()) return false;
                    if (!tk("add") || !tk("%[tmp]") || !tk(",") || !tk("%[lvl]") || !tk(",") || !tk("%[lvl]") || !tk(",") || !tk("lsl") || !tk("#1") || !eol()) return false;
                    if (!tk("lsr") || !tk("%[ctype]") || !tk(",") || !tk("%[clidr]") || !tk(",") || !tk("%[tmp]") || !eol()) return false;
                    if (!tk("and") || !tk("%[ctype]") || !tk(",") || !tk("%[ctype]") || !tk(",") || !tk("#7") || !eol()) return false;
                    if (!tk("cbz") || !tk("%[ctype]") || !tk(",") || !tk("5f") || !eol()) return false;
                    if (!tk("cmp") || !tk("%[ctype]") || !tk(",") || !tk("#2") || !eol()) return false;
                    if (!tk("b.lo") || !tk("4f") || !eol()) return false;
                    if (!tk("cmp") || !tk("%[ctype]") || !tk(",") || !tk("#4") || !eol()) return false;
                    if (!tk("b.hi") || !tk("4f") || !eol()) return false;
                    if (!tk("lsl") || !tk("%[tmp]") || !tk(",") || !tk("%[lvl]") || !tk(",") || !tk("#1") || !eol()) return false;
                    if (!tk("msr") || !tk("csselr_el1") || !tk(",") || !tk("%[tmp]") || !eol()) return false;
                    if (!tk("isb") || !eol()) return false;
                    if (!tk("mrs") || !tk("%[ccsidr]") || !tk(",") || !tk("ccsidr_el1") || !eol()) return false;
                    if (!tk("and") || !tk("%[lshift]") || !tk(",") || !tk("%[ccsidr]") || !tk(",") || !tk("#7") || !eol()) return false;
                    if (!tk("add") || !tk("%[lshift]") || !tk(",") || !tk("%[lshift]") || !tk(",") || !tk("#4") || !eol()) return false;
                    if (!tk("cbnz") || !tk("%[ccidx]") || !tk(",") || !tk("20f") || !eol()) return false;
                    if (!tk("ubfx") || !tk("%[way]") || !tk(",") || !tk("%[ccsidr]") || !tk(",") || !tk("#3") || !tk(",") || !tk("#10") || !eol()) return false;
                    if (!tk("ubfx") || !tk("%[mset]") || !tk(",") || !tk("%[ccsidr]") || !tk(",") || !tk("#13") || !tk(",") || !tk("#15") || !eol()) return false;
                    if (!tk("b") || !tk("21f") || !eol()) return false;
                    if (!tk("20:") || !eol()) return false;
                    if (!tk("ubfx") || !tk("%[way]") || !tk(",") || !tk("%[ccsidr]") || !tk(",") || !tk("#3") || !tk(",") || !tk("#21") || !eol()) return false;
                    if (!tk("ubfx") || !tk("%[mset]") || !tk(",") || !tk("%[ccsidr]") || !tk(",") || !tk("#32") || !tk(",") || !tk("#24") || !eol()) return false;
                    if (!tk("21:") || !eol()) return false;
                    if (!tk("clz") || !tk("%w[wshift]") || !tk(",") || !tk("%w[way]") || !eol()) return false;
                    if (!tk("2:") || !eol()) return false;
                    if (!tk("mov") || !tk("%[set]") || !tk(",") || !tk("%[mset]") || !eol()) return false;
                    if (!tk("lsl") || !tk("%[ctype]") || !tk(",") || !tk("%[way]") || !tk(",") || !tk("%[wshift]") || !eol()) return false;
                    if (!tk("orr") || !tk("%[ctype]") || !tk(",") || !tk("%[ctype]") || !tk(",") || !tk("%[lvl]") || !tk(",") || !tk("lsl") || !tk("#1") || !eol()) return false;
                    if (!tk("3:") || !eol()) return false;
                    if (!tk("lsl") || !tk("%[tmp]") || !tk(",") || !tk("%[set]") || !tk(",") || !tk("%[lshift]") || !eol()) return false;
                    if (!tk("orr") || !tk("%[tmp]") || !tk(",") || !tk("%[ctype]") || !tk(",") || !tk("%[tmp]") || !eol()) return false;
                    if (!tk("dc") || !tk("csw") || !tk(",") || !tk("%[tmp]") || !eol()) return false;
                    if (!tk("subs") || !tk("%[set]") || !tk(",") || !tk("%[set]") || !tk(",") || !tk("#1") || !eol()) return false;
                    if (!tk("b.ge") || !tk("3b") || !eol()) return false;
                    if (!tk("subs") || !tk("%[way]") || !tk(",") || !tk("%[way]") || !tk(",") || !tk("#1") || !eol()) return false;
                    if (!tk("b.ge") || !tk("2b") || !eol()) return false;
                    if (!tk("dsb") || !tk("sy") || !eol()) return false;
                    if (!tk("4:") || !eol()) return false;
                    if (!tk("add") || !tk("%[lvl]") || !tk(",") || !tk("%[lvl]") || !tk(",") || !tk("#1") || !eol()) return false;
                    if (!tk("b") || !tk("1b") || !eol()) return false;
                    if (!tk("5:") || !eol()) return false;
                    if (!tk("msr") || !tk("csselr_el1") || !tk(",") || !tk("xzr") || !eol()) return false;
                    if (!tk("dsb") || !tk("sy") || !eol()) return false;
                    if (!tk("isb")) return false;
                    while (p < tpl_len && (tpl[p] == ' ' || tpl[p] == '\n')) ++p;
                    return p == tpl_len;
                };
                if (match_dcache_clean()) {
                    static const char* const ONAMES[11] = {
                        "clidr", "ccidx", "lvl", "ctype", "ccsidr", "lshift",
                        "way", "mset", "wshift", "set", "tmp"
                    };
                    // Virtual regs mapping to x0..x8, x10, x11 (11 caller-saved GPRs, zero callee-saved touched).
                    static const uint8_t OREGS[11] = {RDI, RSI, RDX, RCX, R8, R9, 16, 17, RAX, R10, R11};
                    ExprVal out_lv[11] = {};
                    uint32_t out_beg[11] = {}, out_end[11] = {};
                    int32_t addr_base = alloc_stack(88, 8);
                    int32_t val_base  = alloc_stack(88, 8);
                    bool ok = cur.match(TK_COLON);
                    for (int oi = 0; oi < 11 && ok; ++oi) {
                        if (oi > 0 && !cur.match(TK_COMMA)) { ok = false; break; }
                        if (!cur.match(TK_LBRACK) || cur.kind() != TK_IDENT ||
                            !dev_streq_cstr(cur.tok_str(), cur.tok_len(), ONAMES[oi])) { ok = false; break; }
                        ++cur.pos;
                        if (!cur.match(TK_RBRACK)) { ok = false; break; }
                        unsigned cn = decode_strs(out_c, sizeof(out_c));
                        if ((!dev_streq_cstr(out_c, cn, "=&r") && !dev_streq_cstr(out_c, cn, "=r")) ||
                            !cur.match(TK_LPAREN)) { ok = false; break; }
                        out_beg[oi] = cur.pos;
                        out_lv[oi] = gen_addr(depth + 1);
                        out_end[oi] = cur.pos;
                        const TypeRec& ot = env->types[out_lv[oi].type_id];
                        if (!out_lv[oi].is_lval || out_lv[oi].bit_width || !ty_is_int(ot) || ot.size != 8 ||
                            !cur.match(TK_RPAREN)) { ok = false; break; }
                        a.mov_mr64(RBP, addr_base + oi * 8, RAX);
                    }
                    if (ok && cur.match(TK_COLON) && cur.pos < asm_end && cur.kind() != TK_COLON) ok = false;
                    if (ok && cur.match(TK_COLON) && cur.pos < asm_end) {
                        do {
                            char cl[16];
                            unsigned cn = decode_strs(cl, sizeof(cl));
                            if (!dev_streq_cstr(cl, cn, "cc") && !dev_streq_cstr(cl, cn, "memory")) { ok = false; break; }
                        } while (cur.match(TK_COMMA));
                    }
                    if (ok && cur.pos == asm_end) {
                        a.asm_barrier();
                        a.a64_system(0xd5033f9fu); // dsb sy
                        a.a64_system(0xd5390020u); // mrs x0, clidr_el1
                        a.a64_system(0xd5380741u); // mrs x1, id_aa64mmfr2_el1
                        a.a64_system(0xd3545c21u); // ubfx x1, x1, #20, #4
                        a.a64_system(0xd2800002u); // mov x2, #0
                        a.a64_system(0xf1001c5fu); // 1: cmp x2, #7
                        a.a64_system(0x54000462u); // b.hs 5f
                        a.a64_system(0x8b02044bu); // add x11, x2, x2, lsl #1
                        a.a64_system(0x9acb2403u); // lsr x3, x0, x11
                        a.a64_system(0x92400863u); // and x3, x3, #7
                        a.a64_system(0xb40003e3u); // cbz x3, 5f
                        a.a64_system(0xf100087fu); // cmp x3, #2
                        a.a64_system(0x54000363u); // b.lo 4f
                        a.a64_system(0xf100107fu); // cmp x3, #4
                        a.a64_system(0x54000328u); // b.hi 4f
                        a.a64_system(0xd37ff84bu); // lsl x11, x2, #1
                        a.a64_system(0xd51a000bu); // msr csselr_el1, x11
                        a.a64_system(0xd5033fdfu); // isb
                        a.a64_system(0xd5390004u); // mrs x4, ccsidr_el1
                        a.a64_system(0x92400885u); // and x5, x4, #7
                        a.a64_system(0x910010a5u); // add x5, x5, #4
                        a.a64_system(0xb5000081u); // cbnz x1, 20f
                        a.a64_system(0xd3433086u); // ubfx x6, x4, #3, #10
                        a.a64_system(0xd34d6c87u); // ubfx x7, x4, #13, #15
                        a.a64_system(0x14000003u); // b 21f
                        a.a64_system(0xd3435c86u); // 20: ubfx x6, x4, #3, #21
                        a.a64_system(0xd360dc87u); // ubfx x7, x4, #32, #24
                        a.a64_system(0x5ac010c8u); // 21: clz w8, w6
                        a.a64_system(0xaa0703eau); // 2: mov x10, x7
                        a.a64_system(0x9ac820c3u); // lsl x3, x6, x8
                        a.a64_system(0xaa020463u); // orr x3, x3, x2, lsl #1
                        a.a64_system(0x9ac5214bu); // 3: lsl x11, x10, x5
                        a.a64_system(0xaa0b006bu); // orr x11, x3, x11
                        a.a64_system(0xd5087a4bu); // dc csw, x11
                        a.a64_system(0xf100054au); // subs x10, x10, #1
                        a.a64_system(0x54ffff8au); // b.ge 3b
                        a.a64_system(0xf10004c6u); // subs x6, x6, #1
                        a.a64_system(0x54fffeeau); // b.ge 2b
                        a.a64_system(0xd5033f9fu); // dsb sy
                        a.a64_system(0x91000442u); // 4: add x2, x2, #1
                        a.a64_system(0x17ffffddu); // b 1b
                        a.a64_system(0xd51a001fu); // 5: msr csselr_el1, xzr
                        a.a64_system(0xd5033f9fu); // dsb sy
                        a.a64_system(0xd5033fdfu); // isb
                        a.asm_barrier();
                        for (int oi = 0; oi < 11; ++oi) {
                            a.mov_mr64(RBP, val_base + oi * 8, OREGS[oi]);
                        }
                        for (int oi = 0; oi < 11; ++oi) {
                            a.mov_rm64(RAX, RBP, val_base + oi * 8);
                            a.mov_rm64(RCX, RBP, addr_base + oi * 8);
                            emit_store(out_lv[oi].type_id, RCX, 0, out_lv[oi].addr_space);
                            if (out_beg[oi] + 1 == out_end[oi] && cur.kinds[out_beg[oi]] == TK_IDENT) {
                                int lid = find_local(cur.vals[out_beg[oi]], cur.src + cur.offs[out_beg[oi]], cur.lens[out_beg[oi]]);
                                if (lid >= 0 && sc->locals[lid].known_kind <= 2) sc->locals[lid].known_kind = 0;
                            }
                        }
                        ++const_memo_epoch;
                        cur = saved_cur;
                        return;
                    }
                    err_code = -102;
                    cur = saved_cur;
                    return;
                }
                cur.pos = after_tpl;
            }
            // 64-bit GPR pair load/store (`stp %0, %1, [%2]` + optional trailing barriers/`.inst`,
            // `ldp %0, %1, [%2]`): used by Apple mailbox & DART Gen3 TLBI.
            if (!is_goto && first + 4 <= tpl_len &&
                (dev_streq_cstr(tpl + first, 4, "stp ") || dev_streq_cstr(tpl + first, 4, "ldp "))) {
                bool is_stp = (tpl[first] == 's');
                unsigned p = first + 4;
                auto sp = [&]() { while (p < tpl_len && tpl[p] == ' ') ++p; };
                auto tk = [&](const char* s) {
                    sp(); unsigned j = p;
                    while (*s) if (j >= tpl_len || tpl[j++] != *s++) return false;
                    p = j; return true;
                };
                if ((tk("%0") || tk("%x0")) && tk(",") && (tk("%1") || tk("%x1")) && tk(",") &&
                    tk("[") && (tk("%2") || tk("%x2")) && tk("]")) {
                    uint32_t extra_w[8];
                    unsigned n_extra = 0;
                    bool lines_ok = true;
                    sp();
                    while (p < tpl_len && lines_ok) {
                        if (tpl[p] != '\n') { lines_ok = false; break; }
                        ++p;
                        unsigned ls = p;
                        while (p < tpl_len && tpl[p] != '\n') ++p;
                        const char* ln = tpl + ls; unsigned ll = p - ls;
                        for (unsigned ci = 0; ci + 1 < ll; ++ci)
                            if (ln[ci] == '/' && ln[ci + 1] == '/') { ll = ci; break; }
                        a64_trim_span(ln, ll);
                        if (!ll) continue;
                        if (!is_stp || n_extra >= 8 || !a64_parse_alt_simple_word(ln, ll, extra_w[n_extra])) {
                            lines_ok = false; break;
                        }
                        ++n_extra;
                    }
                    if (lines_ok && is_stp) {
                        bool ok = cur.match(TK_COLON) && cur.match(TK_COLON);
                        for (int ii = 0; ok && ii < 3; ++ii) {
                            if (ii && !cur.match(TK_COMMA)) { ok = false; break; }
                            unsigned cn = decode_strs(in_c, sizeof(in_c));
                            ok = (dev_streq_cstr(in_c, cn, "r") || dev_streq_cstr(in_c, cn, "rZ")) && cur.match(TK_LPAREN);
                            if (ok) {
                                ExprVal v = gen_assign(depth + 1);
                                const TypeRec& vt = env->types[ty_decay(*env, v.type_id)];
                                ok = (ii < 2 ? ((ty_is_int(vt) || vt.kind == TY_PTR) && vt.size <= 8)
                                             : (vt.kind == TY_PTR || (ty_is_int(vt) && vt.size == 8))) &&
                                     cur.match(TK_RPAREN);
                                if (ok && ii < 2) {
                                    if (vt.size < 8) implicit_cast(ty_decay(*env, v.type_id), TID_U64);
                                    a.push(RAX);
                                }
                            }
                        }
                        if (ok && cur.match(TK_COLON) && cur.pos < asm_end) {
                            char cl[16];
                            unsigned cn = decode_strs(cl, sizeof(cl));
                            ok = dev_streq_cstr(cl, cn, "memory");
                        }
                        if (ok && cur.pos == asm_end) {
                            a.mov_rr64(RCX, RAX); // x3 = addr
                            a.pop(R10);           // x10 = hi
                            a.pop(RAX);           // x8 = lo
                            a.asm_barrier();
                            a.a64_system(0xa9002868u); // stp x8, x10, [x3]
                            for (unsigned k = 0; k < n_extra; ++k) a.a64_system(extra_w[k]);
                            a.asm_barrier();
                            ++const_memo_epoch;
                            cur = saved_cur;
                            return;
                        }
                        err_code = -102;
                        cur = saved_cur;
                        return;
                    }
                    if (lines_ok && !is_stp) {
                        bool ok = cur.match(TK_COLON);
                        ExprVal lo_lv{}, hi_lv{};
                        uint32_t lo_tok = 0, lo_end = 0, hi_tok = 0, hi_end = 0;
                        for (int oi = 0; ok && oi < 2; ++oi) {
                            if (oi && !cur.match(TK_COMMA)) { ok = false; break; }
                            unsigned cn = decode_strs(out_c, sizeof(out_c));
                            ok = (dev_streq_cstr(out_c, cn, "=&r") || dev_streq_cstr(out_c, cn, "=r")) && cur.match(TK_LPAREN);
                            if (ok) {
                                uint32_t ts_p = cur.pos;
                                ExprVal lv = gen_addr(depth + 1);
                                const TypeRec& lt = env->types[lv.type_id];
                                ok = lv.is_lval && !lv.bit_width && (ty_is_int(lt) || lt.kind == TY_PTR) && lt.size == 8 &&
                                     cur.match(TK_RPAREN);
                                if (oi == 0) { lo_lv = lv; lo_tok = ts_p; lo_end = cur.pos; }
                                else { hi_lv = lv; hi_tok = ts_p; hi_end = cur.pos; }
                                if (ok) a.push(RAX);
                            }
                        }
                        ok = ok && cur.match(TK_COLON);
                        unsigned cn = ok ? decode_strs(in_c, sizeof(in_c)) : 0;
                        ok = ok && dev_streq_cstr(in_c, cn, "r") && cur.match(TK_LPAREN);
                        if (ok) {
                            ExprVal av = gen_assign(depth + 1);
                            const TypeRec& at = env->types[ty_decay(*env, av.type_id)];
                            ok = (at.kind == TY_PTR || (ty_is_int(at) && at.size == 8)) && cur.match(TK_RPAREN);
                        }
                        if (ok && cur.match(TK_COLON) && cur.pos < asm_end) {
                            char cl[16];
                            unsigned cln = decode_strs(cl, sizeof(cl));
                            ok = dev_streq_cstr(cl, cln, "memory");
                        }
                        if (ok && cur.pos == asm_end) {
                            a.mov_rr64(RCX, RAX); // x3 = addr
                            a.asm_barrier();
                            a.a64_system(0xa9402868u); // ldp x8, x10, [x3]
                            a.asm_barrier();
                            a.pop(RCX); // &hi
                            a.push(RAX); // save lo
                            a.mov_rr64(RAX, R10);
                            emit_store(hi_lv.type_id, RCX, 0, hi_lv.addr_space);
                            a.pop(RAX); // restore lo
                            a.pop(RCX); // &lo
                            emit_store(lo_lv.type_id, RCX, 0, lo_lv.addr_space);
                            if (lo_tok + 2 == lo_end && cur.kinds[lo_tok] == TK_IDENT) {
                                int id = find_local(cur.vals[lo_tok], cur.src + cur.offs[lo_tok], cur.lens[lo_tok]);
                                if (id >= 0 && sc->locals[id].known_kind <= 2) sc->locals[id].known_kind = 0;
                            }
                            if (hi_tok + 2 == hi_end && cur.kinds[hi_tok] == TK_IDENT) {
                                int id = find_local(cur.vals[hi_tok], cur.src + cur.offs[hi_tok], cur.lens[hi_tok]);
                                if (id >= 0 && sc->locals[id].known_kind <= 2) sc->locals[id].known_kind = 0;
                            }
                            ++const_memo_epoch;
                            cur = saved_cur;
                            return;
                        }
                        err_code = -102;
                        cur = saved_cur;
                        return;
                    }
                }
                cur.pos = after_tpl;
            }
            // Fixed-register `.inst` (Apple AMX `amx_op` and Apple WKdm `wkdmc`/`wkdmd`):
            // supports `//` line comments, fixed-register `known_kind == 5` locals (`x0`..`x8`),
            // and compile-time `"i"` constant operand substitution (`%1`, etc.) inside `.inst (...)`.
            if (!is_goto && first + 6 <= tpl_len && dev_streq_cstr(tpl + first, 5, ".inst") && tpl[first + 5] == ' ' &&
                cur.kind() == TK_COLON) {
                const char* line = tpl + first + 5;
                unsigned llen = tpl_len - (first + 5);
                while (llen && (line[llen - 1] == ' ' || line[llen - 1] == '\n')) --llen;
                bool single_line = true;
                unsigned cpos = llen;
                for (unsigned ci = 0; ci < llen; ++ci) {
                    if (line[ci] == '\n') { single_line = false; break; }
                    if (cpos == llen && ci + 1 < llen && line[ci] == '/' && line[ci + 1] == '/') cpos = ci;
                }
                llen = cpos;
                a64_trim_span(line, llen);
                if (single_line && llen > 0) {
                    const uint8_t regs[] = {RDI, RSI, RDX, RCX, R8, R9, 16, 17, RAX};
                    int op_local[8];
                    uint8_t op_mode[8]; // 1=rw(+r), 2=out(=r), 3=in(r), 4=imm(i)
                    int64_t op_imm[8];
                    unsigned n_ops_f = 0, reg_in_mask = 0, reg_out_mask = 0;
                    bool ok = true;
                    // Outputs
                    cur.match(TK_COLON);
                    if (cur.pos < asm_end && cur.kind() != TK_COLON) {
                        do {
                            if (n_ops_f >= 8) { ok = false; break; }
                            unsigned cn = decode_strs(out_c, sizeof(out_c));
                            bool is_rw = dev_streq_cstr(out_c, cn, "+r");
                            bool is_wo = dev_streq_cstr(out_c, cn, "=r") || dev_streq_cstr(out_c, cn, "=&r");
                            if ((!is_rw && !is_wo) || !cur.match(TK_LPAREN) || cur.kind() != TK_IDENT) { ok = false; break; }
                            int id = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                            ++cur.pos;
                            if (id < 0 || !cur.match(TK_RPAREN)) { ok = false; break; }
                            const LocalVar& lv = sc->locals[id];
                            const TypeRec& lt = env->types[lv.type_id];
                            unsigned reg = (unsigned)lv.known_sym_id;
                            if (lv.kind || lv.known_kind != 5 || reg > 8 || (reg_out_mask & (1u << reg)) ||
                                (!ty_is_int(lt) && lt.kind != TY_PTR) || (lt.size != 4 && lt.size != 8)) { ok = false; break; }
                            reg_out_mask |= (1u << reg);
                            if (is_rw) reg_in_mask |= (1u << reg);
                            op_local[n_ops_f] = id;
                            op_mode[n_ops_f] = is_rw ? 1 : 2;
                            op_imm[n_ops_f] = 0;
                            ++n_ops_f;
                        } while (cur.match(TK_COMMA));
                    }
                    // Inputs
                    if (ok && cur.match(TK_COLON) && cur.pos < asm_end && cur.kind() != TK_COLON) {
                        do {
                            if (n_ops_f >= 8) { ok = false; break; }
                            unsigned cn = decode_strs(in_c, sizeof(in_c));
                            if (dev_streq_cstr(in_c, cn, "r") || dev_streq_cstr(in_c, cn, "rZ")) {
                                if (!cur.match(TK_LPAREN) || cur.kind() != TK_IDENT) { ok = false; break; }
                                int id = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                                ++cur.pos;
                                if (id < 0 || !cur.match(TK_RPAREN)) { ok = false; break; }
                                const LocalVar& lv = sc->locals[id];
                                const TypeRec& lt = env->types[lv.type_id];
                                unsigned reg = (unsigned)lv.known_sym_id;
                                if (lv.kind || lv.known_kind != 5 || reg > 8 || (reg_in_mask & (1u << reg)) ||
                                    (!ty_is_int(lt) && lt.kind != TY_PTR) || (lt.size != 4 && lt.size != 8)) { ok = false; break; }
                                reg_in_mask |= (1u << reg);
                                op_local[n_ops_f] = id;
                                op_mode[n_ops_f] = 3;
                                op_imm[n_ops_f] = 0;
                                ++n_ops_f;
                            } else if (dev_streq_cstr(in_c, cn, "i") || dev_streq_cstr(in_c, cn, "n")) {
                                if (!cur.match(TK_LPAREN)) { ok = false; break; }
                                unsigned ib = cur.pos, level = 1;
                                while (level && cur.pos < asm_end) {
                                    if (cur.kind() == TK_LPAREN) ++level;
                                    else if (cur.kind() == TK_RPAREN) --level;
                                    ++cur.pos;
                                }
                                unsigned ie = cur.pos - 1;
                                int64_t iv = 0;
                                if (level || ib >= ie || try_eval_fast_const(ib, ie, iv) != 1) { ok = false; break; }
                                op_local[n_ops_f] = -1;
                                op_mode[n_ops_f] = 4;
                                op_imm[n_ops_f] = iv;
                                ++n_ops_f;
                            } else { ok = false; break; }
                        } while (cur.match(TK_COMMA));
                    }
                    // Clobbers
                    if (ok && cur.match(TK_COLON) && cur.pos < asm_end) {
                        do {
                            char cl[16];
                            unsigned cln = decode_strs(cl, sizeof(cl));
                            if (!dev_streq_cstr(cl, cln, "memory") && !dev_streq_cstr(cl, cln, "cc")) { ok = false; break; }
                        } while (cur.match(TK_COMMA));
                    }
                    if (ok && cur.pos == asm_end) {
                        // Substitute `%N` immediate placeholders into expr buffer
                        char expr[128];
                        unsigned ew = 0;
                        for (unsigned ci = 0; ci < llen && ok; ++ci) {
                            if (line[ci] == '%' && ci + 1 < llen && line[ci + 1] >= '0' && line[ci + 1] <= '7') {
                                unsigned oi = (unsigned)(line[++ci] - '0');
                                if (oi >= n_ops_f || op_mode[oi] != 4 || op_imm[oi] < 0) { ok = false; break; }
                                uint64_t v = (uint64_t)op_imm[oi];
                                char tmp[24]; unsigned tn = 0;
                                do { tmp[tn++] = (char)('0' + (v % 10ULL)); v /= 10ULL; } while (v);
                                if (ew + tn >= sizeof(expr)) { ok = false; break; }
                                while (tn) expr[ew++] = tmp[--tn];
                            } else {
                                if (ew + 1 >= sizeof(expr)) { ok = false; break; }
                                expr[ew++] = line[ci];
                            }
                        }
                        uint32_t word = 0;
                        if (ok && a64_eval_u32_expr(expr, ew, word)) {
                            a.asm_barrier();
                            for (unsigned oi = 0; oi < n_ops_f; ++oi) {
                                if (op_mode[oi] != 1 && op_mode[oi] != 3) continue;
                                const LocalVar& lv = sc->locals[op_local[oi]];
                                unsigned reg = (unsigned)lv.known_sym_id;
                                if (env->types[lv.type_id].size == 4) a.mov_rm32(regs[reg], RBP, lv.rbp_off);
                                else a.mov_rm64(regs[reg], RBP, lv.rbp_off);
                            }
                            a.a64_system(word);
                            for (unsigned oi = 0; oi < n_ops_f; ++oi) {
                                if (op_mode[oi] != 1 && op_mode[oi] != 2) continue;
                                const LocalVar& lv = sc->locals[op_local[oi]];
                                unsigned reg = (unsigned)lv.known_sym_id;
                                if (env->types[lv.type_id].size == 4) a.mov_mr32(RBP, lv.rbp_off, regs[reg]);
                                else a.mov_mr64(RBP, lv.rbp_off, regs[reg]);
                            }
                            a.asm_barrier();
                            ++const_memo_epoch;
                            cur = saved_cur;
                            return;
                        }
                    }
                    err_code = -102;
                    cur = saved_cur;
                    return;
                }
                cur.pos = after_tpl;
            }
            unsigned prefetch = dev_streq_cstr(tpl, tpl_len, "prfm pldl1keep, %a0") ? 0xf9800100u :
                                dev_streq_cstr(tpl, tpl_len, "prfm pstl1keep, %a0") ? 0xf9800110u : 0;
            A64DcInsn dc = (!is_goto && first < tpl_len && (tpl[first] == 'd' || tpl[first] == '.'))
                ? A64DcInsn::parse(tpl + first, tpl_len - first) : A64DcInsn{};
            A64AtInsn at = (!is_goto && first < tpl_len && (tpl[first] == 'a' || tpl[first] == '.'))
                ? A64AtInsn::parse(tpl + first, tpl_len - first) : A64AtInsn{};
            bool ic_ivau = dev_streq_cstr(tpl, tpl_len, "ic ivau, %0");
            unsigned barrier = sys.word ? sys.word :
                a64_barrier(tpl+first,tpl_len-first,env->compile_flags & CF_A64_AS_V85);
            bool sync = barrier != 0;
            if (!is_goto && (dc.word || at.word || ic_ivau || prefetch || sync)) {
                bool ok = sync;
                if (!sync && cur.match(TK_COLON) && cur.match(TK_COLON)) {
                    unsigned icn = decode_strs(in_c, sizeof(in_c));
                    ok = (prefetch ? (icn == 1 && in_c[0] == 'p')
                                   : (dev_streq_cstr(in_c, icn, "r") || dev_streq_cstr(in_c, icn, "rZ"))) &&
                         cur.match(TK_LPAREN);
                    if (ok) {
                        ExprVal src = gen_assign(depth + 1);
                        const TypeRec& t = env->types[ty_decay(*env, src.type_id)];
                        ok = (t.kind == TY_PTR || (ty_is_int(t) && t.size == 8)) && cur.match(TK_RPAREN);
                    }
                }
                if (sync && cur.kind() == TK_COLON) ok = cur.match(TK_COLON) && cur.match(TK_COLON);
                if (cur.match(TK_COLON)) {
                    char clobber[16];
                    uint32_t n = decode_strs(clobber, sizeof(clobber));
                    ok = ok && dev_streq_cstr(clobber, n, "memory");
                }
                if (ok && cur.pos == asm_end) {
                    a.a64_system(sync ? barrier : prefetch ? prefetch : ic_ivau ? 0xd50b7528u : at.word ? at.word : dc.word);
                    cur = saved_cur;
                    return;
                }
            }
            // Operand-free multi-line barriers / `.inst` sequences (e.g. Apple AMX `amx_set`/`amx_clr`).
            if (!is_goto) {
                cur.pos = after_tpl;
                bool op_ok = true;
                if (cur.kind() == TK_COLON) {
                    op_ok = cur.match(TK_COLON) && cur.match(TK_COLON);
                    if (op_ok && cur.match(TK_COLON) && cur.pos < asm_end) {
                        do {
                            char cl[16];
                            unsigned cln = decode_strs(cl, sizeof(cl));
                            if (!dev_streq_cstr(cl, cln, "memory") && !dev_streq_cstr(cl, cln, "cc")) { op_ok = false; break; }
                        } while (cur.match(TK_COMMA));
                    }
                }
                if (op_ok && cur.pos == asm_end) {
                    uint32_t words[16];
                    unsigned nw = 0;
                    unsigned p = first;
                    bool lines_ok = true;
                    while (p < tpl_len && lines_ok) {
                        unsigned ls = p;
                        while (p < tpl_len && tpl[p] != '\n') ++p;
                        const char* ln = tpl + ls; unsigned ll = p - ls;
                        if (p < tpl_len && tpl[p] == '\n') ++p;
                        for (unsigned ci = 0; ci + 1 < ll; ++ci)
                            if (ln[ci] == '/' && ln[ci + 1] == '/') { ll = ci; break; }
                        a64_trim_span(ln, ll);
                        if (!ll) continue;
                        if (nw >= 16 || !a64_parse_alt_simple_word(ln, ll, words[nw])) { lines_ok = false; break; }
                        ++nw;
                    }
                    if (lines_ok && nw > 0) {
                        a.asm_barrier();
                        for (unsigned k = 0; k < nw; ++k) a.a64_system(words[k]);
                        a.asm_barrier();
                        cur = saved_cur;
                        return;
                    }
                }
                cur.pos = after_tpl;
            }
            // ARMv8.2-SHA3 `eor3 %0.16b, %1.16b, %2.16b, %3.16b` (`lib/raid/xor/arm64/xor-eor3.c`).
            if (!is_goto && !(env->compile_flags & CF_NO_SSE) && cur.kind() == TK_COLON) {
                unsigned p = first;
                auto esp = [&]() { while (p < tpl_len && tpl[p] == ' ') ++p; };
                auto etk = [&](const char* s) {
                    esp(); unsigned j = p;
                    while (*s) if (j >= tpl_len || tpl[j++] != *s++) return false;
                    p = j; return true;
                };
                if (p + 6 <= tpl_len && dev_streq_cstr(tpl + p, 5, ".arch") && tpl[p + 5] == ' ') {
                    while (p < tpl_len && tpl[p] != '\n') ++p;
                    if (p < tpl_len) ++p;
                    while (p < tpl_len && (tpl[p] == ' ' || tpl[p] == '\n')) ++p;
                }
                if (p + 20 <= tpl_len && dev_streq_cstr(tpl + p, 20, ".arch_extension sha3")) {
                    p += 20;
                    while (p < tpl_len && tpl[p] == ' ') ++p;
                    if (p < tpl_len && tpl[p] == '\n') {
                        ++p;
                        while (p < tpl_len && (tpl[p] == ' ' || tpl[p] == '\n')) ++p;
                    }
                }
                if (etk("eor3 ") && etk("%0.16b") && etk(",") && etk("%1.16b") && etk(",") &&
                    etk("%2.16b") && etk(",") && etk("%3.16b")) {
                    while (p < tpl_len && (tpl[p] == ' ' || tpl[p] == '\n')) ++p;
                    if (p == tpl_len) {
                        bool ok = cur.match(TK_COLON) && decode_strs(out_c, sizeof(out_c)) == 2 &&
                                  out_c[0] == '=' && out_c[1] == 'w' && cur.match(TK_LPAREN);
                        if (ok) {
                            ExprVal dst = gen_addr(depth + 1);
                            ok = dst.is_lval && a64_vector(*env, env->types[dst.type_id]) &&
                                 cur.match(TK_RPAREN) && cur.match(TK_COLON);
                            if (ok) a.push(RAX); // &dst
                        }
                        for (int ii = 0; ok && ii < 3; ++ii) {
                            if (ii && !cur.match(TK_COMMA)) { ok = false; break; }
                            ok = decode_strs(in_c, sizeof(in_c)) == 1 && in_c[0] == 'w' && cur.match(TK_LPAREN);
                            if (ok) {
                                ExprVal v = gen_assign(depth + 1);
                                ok = a64_vector(*env, env->types[v.type_id]) && cur.match(TK_RPAREN);
                                if (ok && ii < 2) a.push(RAX);
                            }
                        }
                        if (ok && cur.match(TK_COLON) && cur.pos < asm_end) {
                            do {
                                char cl[16];
                                unsigned cn = decode_strs(cl, sizeof(cl));
                                if (!dev_streq_cstr(cl, cn, "memory") && !dev_streq_cstr(cl, cn, "cc")) { ok = false; break; }
                            } while (cur.match(TK_COMMA));
                        }
                        if (ok && cur.pos == asm_end) {
                            a.pop(R11); // &q
                            a.pop(RCX); // &p
                            a.pop(R10); // &dst
                            a.a64_vector_op(VQ_EOR3, 0);
                            cur = saved_cur;
                            return;
                        }
                        err_code = -102;
                        cur = saved_cur;
                        return;
                    }
                }
                cur.pos = after_tpl;
            }
            if (!is_goto && dev_streq_cstr(tpl, tpl_len, "fcvt %s0, %h1") &&
                cur.match(TK_COLON) && decode_strs(out_c, sizeof(out_c)) == 2 &&
                out_c[0] == '=' && out_c[1] == 'w' && cur.match(TK_LPAREN)) {
                ExprVal dst = gen_addr(depth + 1);
                a.push(RAX);
                if (dst.is_lval && env->types[dst.type_id].kind == TY_F32 &&
                    cur.match(TK_RPAREN) && cur.match(TK_COLON) &&
                    decode_strs(in_c, sizeof(in_c)) == 1 && in_c[0] == 'w' &&
                    cur.match(TK_LPAREN)) {
                    ExprVal src = gen_assign(depth + 1);
                    const TypeRec& t = env->types[src.type_id];
                    if (ty_is_int(t) && t.size == 2 && cur.match(TK_RPAREN) && cur.pos == asm_end) {
                        a.movd_xr(XMM0, RAX);
                        a.fcvt_sh();
                        a.pop(RCX);
                        a.movss_mx(RCX, 0, XMM0);
                        cur = saved_cur;
                        return;
                    }
                }
            }
#endif
            err_code = -102;
            cur = saved_cur;
            cur.pos = after_semi;
            return;
        }

        // Real inline assembly -> mark TU for hybrid GAS `.s` + `/usr/bin/as`!
        atomicOr(&env->has_real_asm, 1u);

        struct AsmOp {
            uint64_t name_hash;
            uint32_t name_off, name_len;
            uint32_t expr_s, expr_e;
            uint32_t expr_tid;
            uint32_t sym_id;
            int64_t  imm_val;
            int32_t  addr_slot;
            int32_t  val_slot;
            uint32_t lbl_off, lbl_len;
            uint8_t  kind;          // 0=reg, 1=mem_reg, 2=mem_sym, 3=imm_const, 4=imm_sym, 5=cc_flag, 6=goto_lbl
            uint8_t  reg;           // 0..15
            uint8_t  size_bytes;    // 1,2,4,8
            uint8_t  is_output;
            uint8_t  addr_space;    // 0=normal, 1=__seg_gs, 2=__seg_fs
            uint8_t  is_rw;
            uint8_t  is_early;
            uint8_t  cc_code;
            uint8_t  allow_reg;
            uint8_t  allow_mem;
            uint8_t  allow_imm;
            uint8_t  want_qreg;     // 'q'/'Q' -> prefer RAX/RCX/RDX/RBX
            uint8_t  is_reg_var;    // global register var (`current_stack_pointer` -> %rsp directly!)
            int8_t   fixed_reg;     // -1 if none, else 0..15
            int8_t   tied_to;       // -1 if none, else output idx
        };

        static constexpr int MAX_ASM_OPS = 24;
        AsmOp ops[MAX_ASM_OPS];
        int n_ops = 0;
        int n_outputs = 0;
        uint32_t clobber_mask = 0;

        auto parse_cc_str = [](const char* s, uint32_t l) -> uint8_t {
            if (dev_streq_cstr(s, l, "e") || dev_streq_cstr(s, l, "z")) return CC_E;
            if (dev_streq_cstr(s, l, "ne") || dev_streq_cstr(s, l, "nz")) return CC_NE;
            if (dev_streq_cstr(s, l, "c") || dev_streq_cstr(s, l, "b") || dev_streq_cstr(s, l, "nae")) return CC_B;
            if (dev_streq_cstr(s, l, "nc") || dev_streq_cstr(s, l, "nb") || dev_streq_cstr(s, l, "ae")) return CC_AE;
            if (dev_streq_cstr(s, l, "a") || dev_streq_cstr(s, l, "nbe")) return CC_A;
            if (dev_streq_cstr(s, l, "be") || dev_streq_cstr(s, l, "na")) return CC_BE;
            if (dev_streq_cstr(s, l, "s")) return CC_S;
            if (dev_streq_cstr(s, l, "ns")) return CC_NS;
            if (dev_streq_cstr(s, l, "o")) return CC_O;
            if (dev_streq_cstr(s, l, "no")) return CC_NO;
            if (dev_streq_cstr(s, l, "p") || dev_streq_cstr(s, l, "pe")) return CC_P;
            if (dev_streq_cstr(s, l, "np") || dev_streq_cstr(s, l, "po")) return CC_NP;
            if (dev_streq_cstr(s, l, "l") || dev_streq_cstr(s, l, "nge")) return CC_L;
            if (dev_streq_cstr(s, l, "ge") || dev_streq_cstr(s, l, "nl")) return CC_GE;
            if (dev_streq_cstr(s, l, "le") || dev_streq_cstr(s, l, "ng")) return CC_LE;
            if (dev_streq_cstr(s, l, "g") || dev_streq_cstr(s, l, "nle")) return CC_G;
            return CC_E;
        };

        auto parse_operand_list = [&](bool is_out) {
            while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                if (n_ops >= MAX_ASM_OPS) {
                    while (cur.pos < cur.end && cur.kind() != TK_COLON) cur.pos++;
                    break;
                }
                AsmOp& op = ops[n_ops];
                memset(&op, 0, sizeof(op));
                op.fixed_reg = -1;
                op.tied_to = -1;
                op.is_output = is_out ? 1 : 0;
                op.size_bytes = 8;

                // Optional `[name]`
                if (cur.match(TK_LBRACK)) {
                    if (cur.kind() == TK_IDENT) {
                        op.name_hash = cur.tok_val();
                        op.name_off  = cur.tok_off();
                        op.name_len  = cur.tok_len();
                        cur.pos++;
                    }
                    cur.match(TK_RBRACK);
                }

                // Constraint string
                char cstr[64];
                uint32_t clen = decode_strs(cstr, 63);
                uint32_t ci = 0;
                while (ci < clen && cstr[ci] != ',') {
                    char ch = cstr[ci++];
                    if (ch == '=') { op.is_output = 1; }
                    else if (ch == '+') { op.is_output = 1; op.is_rw = 1; }
                    else if (ch == '&') { op.is_early = 1; }
                    else if (ch == '@' && ci + 2 <= clen && cstr[ci] == 'c' && cstr[ci+1] == 'c') {
                        ci += 2;
                        op.kind = 5; // cc_flag
                        op.cc_code = parse_cc_str(cstr + ci, clen - ci);
                        break;
                    }
                    else if (ch == 'a') { op.fixed_reg = RAX; op.allow_reg = 1; }
                    else if (ch == 'b') { op.fixed_reg = RBX; op.allow_reg = 1; }
                    else if (ch == 'c') { op.fixed_reg = RCX; op.allow_reg = 1; }
                    else if (ch == 'd') { op.fixed_reg = RDX; op.allow_reg = 1; }
                    else if (ch == 'S') { op.fixed_reg = RSI; op.allow_reg = 1; }
                    else if (ch == 'D') { op.fixed_reg = RDI; op.allow_reg = 1; }
                    else if (ch == 'A') { op.fixed_reg = RAX; op.allow_reg = 1; clobber_mask |= (1u << RDX); }
                    else if (ch == 'q' || ch == 'Q') { op.allow_reg = 1; op.want_qreg = 1; }
                    else if (ch == 'r' || ch == 'R' || ch == 'l' || ch == 'U') { op.allow_reg = 1; }
                    else if (ch == 'g') { op.allow_reg = 1; op.allow_mem = 1; op.allow_imm = 1; }
                    else if (ch == 'm' || ch == 'o' || ch == 'V') { op.allow_mem = 1; }
                    else if (ch == 'p') { op.allow_imm = 1; op.allow_reg = 1; }
                    else if (ch == 'i' || ch == 'n' || ch == 'N' || ch == 'I' || ch == 'J' ||
                             ch == 'K' || ch == 'L' || ch == 'M' || ch == 'e' || ch == 'Z' || ch == 's') {
                        op.allow_imm = 1;
                    } else if (ch >= '0' && ch <= '9') {
                        int tidx = ch - '0';
                        while (ci < clen && cstr[ci] >= '0' && cstr[ci] <= '9') tidx = tidx * 10 + (cstr[ci++] - '0');
                        if (tidx < n_outputs) op.tied_to = (int8_t)tidx;
                    } else if (ch == '[') {
                        uint32_t ns = ci;
                        while (ci < clen && cstr[ci] != ']') ci++;
                        uint32_t nl = ci - ns;
                        if (ci < clen) ci++;
                        uint64_t nh = fnv1a_hash(cstr + ns, nl);
                        for (int k = 0; k < n_outputs; k++) {
                            if (ops[k].name_len == nl && ops[k].name_hash == nh &&
                                dev_streq(cur.src + ops[k].name_off, ops[k].name_len, cstr + ns, nl)) {
                                op.tied_to = (int8_t)k; break;
                            }
                        }
                    }
                }

                // Operand expression `( expr )`
                if (cur.kind() == TK_LPAREN) {
                    op.expr_s = cur.pos + 1;
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    op.expr_e = (cur.pos > op.expr_s) ? (cur.pos - 1) : op.expr_s;
                }
                n_ops++;
                if (is_out) n_outputs++;
                if (!cur.match(TK_COMMA)) break;
            }
        };

        // 2. Parse : outputs : inputs : clobbers : goto_labels
        if (cur.match(TK_COLON)) {
            parse_operand_list(true);
            if (cur.match(TK_COLON)) {
                parse_operand_list(false);
                if (cur.match(TK_COLON)) {
                    // Clobbers
                    while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                        char cl[32];
                        uint32_t cll = decode_strs(cl, 31);
                        const char* r = (cll > 0 && cl[0] == '%') ? (cl + 1) : cl;
                        uint32_t rl = (cll > 0 && cl[0] == '%') ? (cll - 1) : cll;
                        if (dev_streq_cstr(r, rl, "rax") || dev_streq_cstr(r, rl, "eax") || dev_streq_cstr(r, rl, "ax") || dev_streq_cstr(r, rl, "al")) clobber_mask |= (1u << RAX);
                        else if (dev_streq_cstr(r, rl, "rcx") || dev_streq_cstr(r, rl, "ecx") || dev_streq_cstr(r, rl, "cx") || dev_streq_cstr(r, rl, "cl")) clobber_mask |= (1u << RCX);
                        else if (dev_streq_cstr(r, rl, "rdx") || dev_streq_cstr(r, rl, "edx") || dev_streq_cstr(r, rl, "dx") || dev_streq_cstr(r, rl, "dl")) clobber_mask |= (1u << RDX);
                        else if (dev_streq_cstr(r, rl, "rbx") || dev_streq_cstr(r, rl, "ebx") || dev_streq_cstr(r, rl, "bx") || dev_streq_cstr(r, rl, "bl")) clobber_mask |= (1u << RBX);
                        else if (dev_streq_cstr(r, rl, "rsi") || dev_streq_cstr(r, rl, "esi") || dev_streq_cstr(r, rl, "si")) clobber_mask |= (1u << RSI);
                        else if (dev_streq_cstr(r, rl, "rdi") || dev_streq_cstr(r, rl, "edi") || dev_streq_cstr(r, rl, "di")) clobber_mask |= (1u << RDI);
                        else if (dev_streq_cstr(r, rl, "r8") || dev_streq_cstr(r, rl, "r8d")) clobber_mask |= (1u << R8);
                        else if (dev_streq_cstr(r, rl, "r9") || dev_streq_cstr(r, rl, "r9d")) clobber_mask |= (1u << R9);
                        else if (dev_streq_cstr(r, rl, "r10") || dev_streq_cstr(r, rl, "r10d")) clobber_mask |= (1u << R10);
                        else if (dev_streq_cstr(r, rl, "r11") || dev_streq_cstr(r, rl, "r11d")) clobber_mask |= (1u << R11);
                        else if (dev_streq_cstr(r, rl, "r12") || dev_streq_cstr(r, rl, "r12d")) clobber_mask |= (1u << R12);
                        else if (dev_streq_cstr(r, rl, "r13") || dev_streq_cstr(r, rl, "r13d")) clobber_mask |= (1u << R13);
                        else if (dev_streq_cstr(r, rl, "r14") || dev_streq_cstr(r, rl, "r14d")) clobber_mask |= (1u << R14);
                        else if (dev_streq_cstr(r, rl, "r15") || dev_streq_cstr(r, rl, "r15d")) clobber_mask |= (1u << R15);
                        if (!cur.match(TK_COMMA)) break;
                    }
                    if (cur.match(TK_COLON)) {
                        // Goto labels (`asm goto (... : : : : lbl1, lbl2)`)
                        while (cur.pos < cur.end && n_ops < MAX_ASM_OPS) {
                            if (cur.kind() == TK_IDENT) {
                                AsmOp& op = ops[n_ops++];
                                memset(&op, 0, sizeof(op));
                                op.kind = 6; // goto_lbl
                                op.name_hash = cur.tok_val();
                                op.name_off  = cur.tok_off();
                                op.name_len  = cur.tok_len();
                                op.lbl_off   = cur.tok_off();
                                op.lbl_len   = cur.tok_len();
                                op.fixed_reg = -1; op.tied_to = -1;
                                cur.pos++;
                            }
                            if (!cur.match(TK_COMMA)) break;
                        }
                    }
                }
            }
        }

        // 3. Classify operands & allocate registers cleanly (avoiding conflicts + clobbers!)
        uint32_t used_regs = 0;
        // Pass 3a: reserve global register variables (e.g. ASM_CALL_CONSTRAINT `"+r"(current_stack_pointer)`) & fixed regs first!
        for (int i = 0; i < n_ops; i++) {
            if (ops[i].kind == 5 || ops[i].kind == 6) continue;
            if (ops[i].expr_s + 1 == ops[i].expr_e && cur.kinds[ops[i].expr_s] == TK_IDENT) {
                uint32_t ep = ops[i].expr_s;
                int32_t li = find_local(cur.vals[ep], cur.src + cur.offs[ep], cur.lens[ep]);
                if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind == 3 &&
                    ops[i].fixed_reg < 0 && ops[i].tied_to < 0 && ops[i].allow_reg) {
                    // Local explicit register variable (`register unsigned long __val_gu asm("%rdx");`)!
                    ops[i].fixed_reg = (int8_t)sc->locals[li].known_sym_id;
                }
                if (li < 0) {
                    int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[ep], cur.src + cur.offs[ep], cur.lens[ep]);
                    if (sid >= 0 && env->syms[sid].section == SEC_REGVAR) {
                        uint8_t rr = RSP;
                        if (env->syms[sid].asm_name_len > 0) {
                            const char* rn = tu_str_ptr(*env, cur.src, env->syms[sid].asm_name_off);
                            uint32_t rl = env->syms[sid].asm_name_len;
                            if (rl > 0 && rn[0] == '%') { rn++; rl--; }
                            if (dev_streq_cstr(rn, rl, "rsp") || dev_streq_cstr(rn, rl, "esp")) rr = RSP;
                            else if (dev_streq_cstr(rn, rl, "rbp") || dev_streq_cstr(rn, rl, "ebp")) rr = RBP;
                            else if (dev_streq_cstr(rn, rl, "rbx") || dev_streq_cstr(rn, rl, "ebx")) rr = RBX;
                        }
                        ops[i].kind = 0;
                        ops[i].fixed_reg = (int8_t)rr;
                        ops[i].reg = rr;
                        ops[i].size_bytes = 8;
                        ops[i].is_reg_var = 1;
                        used_regs |= (1u << rr);
                        continue;
                    }
                }
            }
            if (ops[i].fixed_reg >= 0 && ops[i].tied_to < 0) {
                ops[i].kind = 0;
                ops[i].reg = (uint8_t)ops[i].fixed_reg;
                used_regs |= (1u << ops[i].reg);
            }
        }
        // Pass 3b: classify immediates & direct memory symbols
        for (int i = 0; i < n_ops; i++) {
            AsmOp& op = ops[i];
            if (op.kind == 5 || op.kind == 6 || op.fixed_reg >= 0 || op.tied_to >= 0) continue;
            if (!op.is_output && op.allow_imm) {
                int64_t iv = 0;
                if (is_range_pure_const(op.expr_s, op.expr_e, iv)) {
                    op.kind = 3; op.imm_val = iv; continue;
                }
                uint32_t gsid = 0; int64_t gadd = 0;
                if (try_extract_global_sym_expr(op.expr_s, op.expr_e, false, gsid, gadd)) {
                    op.kind = 4; op.sym_id = gsid; op.imm_val = gadd; continue;
                }
                // String-literal immediate `"i"(__FILE__)` (e.g. Linux CONFIG_DEBUG_BUGVERBOSE `__bug_table`)!
                uint32_t ss = op.expr_s, se = op.expr_e;
                while (ss + 1 < se && cur.kinds[ss] == TK_LPAREN && cur.kinds[se - 1] == TK_RPAREN) { ss++; se--; }
                if (ss < se && cur.kinds[ss] == TK_STR) {
                    bool all_str = true;
                    for (uint32_t sp = ss; sp < se; sp++) if (cur.kinds[sp] != TK_STR) { all_str = false; break; }
                    if (all_str) {
                        TokCursor sc_str{cur.ts, ss, se, cur.dscr};
                        uint32_t slen = 0;
                        uint32_t roff = emit_string_to_rodata(sc_str, *env, slen);
                        op.kind = 7; op.imm_val = (int64_t)roff; continue;
                    }
                }
                if (!op.allow_reg && !op.allow_mem) {
                    TokCursor ec{cur.ts, op.expr_s, op.expr_e, cur.dscr};
                    LocalTypedefTable lt = get_ltabs();
                    ConstEval ev{ec, *env, 0, &lt};
                    int64_t cv = ev.eval_cond();
                    if (ec.pos == op.expr_e && !ev.failed) {
                        op.kind = 3; op.imm_val = cv; continue;
                    }
                }
            }
            if (op.allow_mem && !op.allow_reg) {
                uint32_t gsid = 0; int64_t gadd = 0;
                if (try_extract_global_sym_expr(op.expr_s, op.expr_e, true, gsid, gadd)) {
                    op.kind = 2; op.sym_id = gsid; op.imm_val = gadd; continue;
                }
                op.kind = 1; // mem_reg: will allocate addr reg below!
            } else {
                op.kind = 0; // general reg
            }
        }
        // Pass 3c: allocate GP registers for remaining reg and mem_reg operands
        static const uint8_t Q_POOL[14] = {RAX, RCX, RDX, RBX, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15};
        static const uint8_t R_POOL[14] = {RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11, RBX, R12, R13, R14, R15};
        for (int i = 0; i < n_ops; i++) {
            AsmOp& op = ops[i];
            if (op.tied_to >= 0 || op.fixed_reg >= 0) continue;
            if (op.kind != 0 && op.kind != 1) continue;
            const uint8_t* pool = op.want_qreg ? Q_POOL : R_POOL;
            uint32_t avoid = used_regs | clobber_mask;
            int chosen = -1;
            for (int k = 0; k < 14; k++) {
                if (!(avoid & (1u << pool[k]))) { chosen = pool[k]; break; }
            }
            if (chosen < 0) {
                for (int k = 0; k < 14; k++) {
                    if (!(used_regs & (1u << pool[k]))) { chosen = pool[k]; break; }
                }
            }
            if (chosen < 0) chosen = RAX;
            op.reg = (uint8_t)chosen;
            used_regs |= (1u << op.reg);
        }
        // Pass 3d: resolve tied inputs ("0" / "[name]")
        for (int i = 0; i < n_ops; i++) {
            if (ops[i].tied_to >= 0) {
                int t = ops[i].tied_to;
                ops[i].kind = ops[t].kind;
                ops[i].reg  = ops[t].reg;
                ops[i].sym_id = ops[t].sym_id;
                ops[i].imm_val = ops[t].imm_val;
            }
        }

        // 4. Evaluate all C operand expressions into dedicated stack temp slots (ZERO reg collisions!)
        for (int i = 0; i < n_ops; i++) {
            AsmOp& op = ops[i];
            if (op.kind == 6 || op.is_reg_var || op.expr_s >= op.expr_e) continue;
            cur.pos = op.expr_s;
            cur.end = op.expr_e;
            if (op.is_output) {
                if (op.kind == 2) {
                    // Direct global mem symbol — just infer type size + addr_space
                    uint32_t sa = a.pos, sr = a.num_relocs; bool sov = a.overflow;
                    ExprVal v = gen_addr(depth + 1);
                    a.pos = sa; a.num_relocs = sr; a.overflow = sov;
                    op.expr_tid = v.type_id;
                    op.addr_space = v.addr_space;
                    uint32_t sz = env->types[v.type_id].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                } else {
                    ExprVal lv = gen_addr(depth + 1);
                    op.expr_tid = lv.type_id;
                    op.addr_space = lv.addr_space;
                    uint32_t sz = env->types[lv.type_id].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                    op.addr_slot = alloc_stack(8, 8);
                    a.mov_mr64(RBP, op.addr_slot, RAX);
                    op.val_slot = alloc_stack(8, 8);
                    if (op.kind == 1) {
                        // mem_reg: val_slot holds the lvalue ADDRESS to load into (%reg)!
                        a.mov_mr64(RBP, op.val_slot, RAX);
                    } else if (op.is_rw && op.kind == 0) {
                        // "+r": load current value into val_slot!
                        emit_load(lv.type_id, RAX, 0, lv.addr_space);
                        a.mov_mr64(RBP, op.val_slot, RAX);
                    }
                }
            } else {
                if (op.kind == 0) {
                    ExprVal iv = gen_assign(depth + 1);
                    uint32_t dt = ty_decay(*env, iv.type_id);
                    op.expr_tid = dt;
                    uint32_t sz = env->types[dt].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                    if (op.tied_to >= 0) {
                        // Tied input overwrites output's input val_slot!
                        a.mov_mr64(RBP, ops[op.tied_to].val_slot, RAX);
                        op.val_slot = ops[op.tied_to].val_slot;
                    } else {
                        op.val_slot = alloc_stack(8, 8);
                        a.mov_mr64(RBP, op.val_slot, RAX);
                    }
                } else if (op.kind == 1) {
                    ExprVal lv = gen_addr(depth + 1);
                    op.expr_tid = lv.type_id;
                    op.addr_space = lv.addr_space;
                    uint32_t sz = env->types[lv.type_id].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                    op.val_slot = alloc_stack(8, 8);
                    a.mov_mr64(RBP, op.val_slot, RAX);
                } else if (op.kind == 2) {
                    uint32_t sa = a.pos, sr = a.num_relocs; bool sov = a.overflow;
                    ExprVal v = gen_addr(depth + 1);
                    a.pos = sa; a.num_relocs = sr; a.overflow = sov;
                    op.expr_tid = env->syms[op.sym_id].type_id;
                    op.addr_space = v.addr_space;
                    uint32_t sz = env->types[op.expr_tid].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                }
            }
        }

        // 5. Save any callee-saved registers used or clobbered by this asm block into [rbp - slot] (RSP untouched!)
        static const uint8_t CALLEE_R[5] = {RBX, R12, R13, R14, R15};
        uint32_t touch_mask = used_regs | clobber_mask;
        int32_t csave_slot[5] = {0, 0, 0, 0, 0};
        for (int r = 0; r < 5; r++) {
            if (touch_mask & (1u << CALLEE_R[r])) {
                csave_slot[r] = alloc_stack(8, 8);
                a.mov_mr64(RBP, csave_slot[r], CALLEE_R[r]);
            }
        }

        // 6. Load input / read-write / mem_reg registers right before IR_INLINE_ASM!
        for (int i = 0; i < n_ops; i++) {
            const AsmOp& op = ops[i];
            if (op.is_reg_var) continue;
            if (op.kind == 0) {
                if (!op.is_output || op.is_rw) {
                    a.mov_rm64(op.reg, RBP, op.val_slot);
                }
            } else if (op.kind == 1) {
                a.mov_rm64(op.reg, RBP, op.val_slot);
            }
        }

        // 7. Re-decode template (Pass 4 nested `asm` operands may have reused sc->asm_tpl!) and instantiate -> env.asm_text!
        cur.pos = tpl_tok_s;
        cur.end = tpl_tok_e;
        tpl_len = decode_strs(tpl, 4095);
        for (int i = 0; i < n_ops; i++) {
            if ((ops[i].kind == 2 || ops[i].kind == 4) && ops[i].sym_id < env->num_syms) {
                env->syms[ops[i].sym_id].is_referenced = 2;
            }
        }
        char* inst = sc->asm_inst;
        uint32_t ipos = 0;
        const uint32_t icap = 8190;
        auto putc_i = [&](char c) { if (ipos < icap) inst[ipos++] = c; };
        auto puts_i = [&](const char* s, uint32_t l) { for (uint32_t k = 0; k < l && ipos < icap; k++) inst[ipos++] = s[k]; };
        auto put_cstr = [&](const char* s) { while (*s && ipos < icap) inst[ipos++] = *s++; };
        auto put_i64 = [&](int64_t v) {
            if (v < 0) { putc_i('-'); v = -v; }
            char tmp[24]; int k = 0;
            uint64_t u = (uint64_t)v;
            do { tmp[k++] = '0' + (char)(u % 10); u /= 10; } while (u);
            while (k--) putc_i(tmp[k]);
        };
        auto put_reg = [&](uint8_t r, char mod, uint8_t sz, bool no_pct) {
            static const char* R64[16] = {"rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi","r8","r9","r10","r11","r12","r13","r14","r15"};
            static const char* R32[16] = {"eax","ecx","edx","ebx","esp","ebp","esi","edi","r8d","r9d","r10d","r11d","r12d","r13d","r14d","r15d"};
            static const char* R16[16] = {"ax","cx","dx","bx","sp","bp","si","di","r8w","r9w","r10w","r11w","r12w","r13w","r14w","r15w"};
            static const char* R8L[16] = {"al","cl","dl","bl","spl","bpl","sil","dil","r8b","r9b","r10b","r11b","r12b","r13b","r14b","r15b"};
            static const char* R8H[4]  = {"ah","ch","dh","bh"};
            if (!no_pct) putc_i('%');
            if (mod == 'h' && r < 4) put_cstr(R8H[r]);
            else if (mod == 'b' || (mod == 0 && sz == 1)) put_cstr(R8L[r & 15]);
            else if (mod == 'w' || (mod == 0 && sz == 2)) put_cstr(R16[r & 15]);
            else if (mod == 'k' || (mod == 0 && sz == 4)) put_cstr(R32[r & 15]);
            else put_cstr(R64[r & 15]);
        };
        auto put_sym_name = [&](uint32_t sid) {
            const SymRec& s = env->syms[sid];
            if (s.asm_name_len > 0) puts_i(tu_str_ptr(*env, cur.src, s.asm_name_off), s.asm_name_len);
            else puts_i(tu_str_ptr(*env, cur.src, s.name_off), s.name_len);
        };

        uint32_t uniq_id = func_sym_id * 1024u + (asm_seq++);
        uint32_t ti = 0;
        bool in_dialect = false;
        while (ti < tpl_len) {
            char c = tpl[ti++];
            if (c == '{') {
                // Only enter AT&T/Intel dialect mode `{att|intel}` if matching `|` precedes `}`!
                bool has_bar = false;
                for (uint32_t k = ti; k < tpl_len && tpl[k] != '}' && tpl[k] != '\n'; k++) {
                    if (tpl[k] == '|') { has_bar = true; break; }
                }
                if (has_bar) { in_dialect = true; continue; }
                putc_i(c); continue;
            }
            if (c == '|' && in_dialect) {
                while (ti < tpl_len && tpl[ti] != '}') ti++;
                if (ti < tpl_len) ti++;
                in_dialect = false;
                continue;
            }
            if (c == '}' && in_dialect) { in_dialect = false; continue; }
            if (c != '%') { putc_i(c); continue; }
            if (ti >= tpl_len) { putc_i('%'); break; }
            char nc = tpl[ti];
            if (nc == '%') { putc_i('%'); ti++; continue; }
            if (nc == '=') { put_i64((int64_t)uniq_id); ti++; continue; }
            if (nc == '{' || nc == '}' || nc == '|') { putc_i(nc); ti++; continue; }

            char mod = 0;
            if (nc == 'b' || nc == 'h' || nc == 'w' || nc == 'k' || nc == 'q' ||
                nc == 'c' || nc == 'n' || nc == 'P' || nc == 'a' || nc == 'l' ||
                nc == 'z' || nc == 'V' || nc == 'p') {
                mod = nc; ti++;
            }
            int op_idx = -1;
            if (ti < tpl_len && tpl[ti] == '[') {
                ti++;
                uint32_t ns = ti;
                while (ti < tpl_len && tpl[ti] != ']') ti++;
                uint32_t nl = ti - ns;
                if (ti < tpl_len) ti++;
                uint64_t nh = fnv1a_hash(tpl + ns, nl);
                for (int k = 0; k < n_ops; k++) {
                    if (ops[k].name_len == nl && ops[k].name_hash == nh &&
                        dev_streq(cur.src + ops[k].name_off, ops[k].name_len, tpl + ns, nl)) {
                        op_idx = k; break;
                    }
                }
            } else if (ti < tpl_len && tpl[ti] >= '0' && tpl[ti] <= '9') {
                int idx = tpl[ti++] - '0';
                if (ti < tpl_len && tpl[ti] >= '0' && tpl[ti] <= '9' && (idx * 10 + (tpl[ti] - '0')) < n_ops) {
                    idx = idx * 10 + (tpl[ti++] - '0');
                }
                if (idx < n_ops) op_idx = idx;
            }

            if (op_idx < 0) {
                putc_i('%'); if (mod) putc_i(mod);
                continue;
            }

            const AsmOp& op = ops[op_idx];
            if (mod == 'z') {
                putc_i(op.size_bytes == 1 ? 'b' : (op.size_bytes == 2 ? 'w' : (op.size_bytes == 4 ? 'l' : 'q')));
                continue;
            }
            if (op.kind == 6 || mod == 'l') {
                // C goto label: .Lclbl_<func_sym_id>[_i<inline_id>]_<name>
                put_cstr(".Lclbl_"); put_i64((int64_t)func_sym_id);
                if (cur_inline_id > 0) { put_cstr("_i"); put_i64((int64_t)cur_inline_id); }
                putc_i('_');
                puts_i(cur.src + op.lbl_off, op.lbl_len);
            } else if (op.kind == 0) {
                put_reg(op.reg, (mod == 'V') ? 'q' : mod, op.size_bytes, mod == 'V');
            } else if (op.kind == 1) {
                if (mod == 'a' || mod == 'P' || mod == 'c') {
                    put_reg(op.reg, 'q', 8, false);
                } else {
                    if (op.addr_space == 1) put_cstr("%gs:");
                    else if (op.addr_space == 2) put_cstr("%fs:");
                    putc_i('('); put_reg(op.reg, 'q', 8, false); putc_i(')');
                }
            } else if (op.kind == 2) {
                if (mod != 'c' && mod != 'P' && mod != 'a') {
                    if (op.addr_space == 1) put_cstr("%gs:");
                    else if (op.addr_space == 2) put_cstr("%fs:");
                }
                put_sym_name(op.sym_id);
                if (op.imm_val > 0) { putc_i('+'); put_i64(op.imm_val); }
                else if (op.imm_val < 0) { put_i64(op.imm_val); }
                if (mod != 'c' && mod != 'P' && mod != 'a') put_cstr("(%rip)");
            } else if (op.kind == 3) {
                int64_t v = (mod == 'n') ? -op.imm_val : op.imm_val;
                if (mod != 'c' && mod != 'n' && mod != 'P' && mod != 'a') putc_i('$');
                put_i64(v);
            } else if (op.kind == 4) {
                if (mod != 'c' && mod != 'P' && mod != 'a') putc_i('$');
                put_sym_name(op.sym_id);
                if (op.imm_val > 0) { putc_i('+'); put_i64(op.imm_val); }
                else if (op.imm_val < 0) { put_i64(op.imm_val); }
            } else if (op.kind == 7) {
                if (mod != 'c' && mod != 'P' && mod != 'a') putc_i('$');
                put_cstr("__gpucc_rodata");
                if (op.imm_val > 0) { putc_i('+'); put_i64(op.imm_val); }
            }
        }
        putc_i('\n');

        // Tier-1 On-GPU Inline-ASM Encoder: encodes common 1-instruction kernel inline asm
        // directly into IR_RAW_BYTES with ZERO GAS! Complex/directive/label asm falls through cleanly to Mini-GAS!
        auto try_encode_simple_asm = [&](const char* s, uint32_t len, uint8_t out[16], uint8_t& olen) -> bool {
            olen = 0;
            uint32_t p = 0;
            auto skip_ws_cmt = [&]() {
                while (p < len) {
                    if (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r' || s[p] == ';') { p++; continue; }
                    if (p + 1 < len && s[p] == '/' && s[p + 1] == '*') {
                        p += 2;
                        while (p + 1 < len && !(s[p] == '*' && s[p + 1] == '/')) p++;
                        if (p + 1 < len) p += 2; else p = len;
                        continue;
                    }
                    break;
                }
            };
            auto parse_reg = [&](uint8_t& reg, uint8_t& sz) -> bool {
                while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
                if (p >= len || s[p] != '%') return false;
                p++;
                uint32_t rs = p;
                while (p < len && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= '0' && s[p] <= '9'))) p++;
                uint32_t rl = p - rs;
                const char* r = s + rs;
                // 64-bit
                if (rl == 3 && r[0] == 'r') {
                    if (r[1]=='a'&&r[2]=='x') { reg=0; sz=8; return true; }
                    if (r[1]=='c'&&r[2]=='x') { reg=1; sz=8; return true; }
                    if (r[1]=='d'&&r[2]=='x') { reg=2; sz=8; return true; }
                    if (r[1]=='b'&&r[2]=='x') { reg=3; sz=8; return true; }
                    if (r[1]=='s'&&r[2]=='p') { reg=4; sz=8; return true; }
                    if (r[1]=='b'&&r[2]=='p') { reg=5; sz=8; return true; }
                    if (r[1]=='s'&&r[2]=='i') { reg=6; sz=8; return true; }
                    if (r[1]=='d'&&r[2]=='i') { reg=7; sz=8; return true; }
                    if (r[1]=='1'&&r[2]>='0'&&r[2]<='5') { reg=10+(r[2]-'0'); sz=8; return true; }
                }
                if (rl == 2 && r[0] == 'r' && r[1] >= '8' && r[1] <= '9') { reg = (uint8_t)(r[1]-'0'); sz=8; return true; }
                // 32-bit
                if (rl == 3 && r[0] == 'e') {
                    if (r[1]=='a'&&r[2]=='x') { reg=0; sz=4; return true; }
                    if (r[1]=='c'&&r[2]=='x') { reg=1; sz=4; return true; }
                    if (r[1]=='d'&&r[2]=='x') { reg=2; sz=4; return true; }
                    if (r[1]=='b'&&r[2]=='x') { reg=3; sz=4; return true; }
                    if (r[1]=='s'&&r[2]=='p') { reg=4; sz=4; return true; }
                    if (r[1]=='b'&&r[2]=='p') { reg=5; sz=4; return true; }
                    if (r[1]=='s'&&r[2]=='i') { reg=6; sz=4; return true; }
                    if (r[1]=='d'&&r[2]=='i') { reg=7; sz=4; return true; }
                }
                if (rl == 3 && r[0] == 'r' && r[1] >= '8' && r[1] <= '9' && r[2] == 'd') { reg=(uint8_t)(r[1]-'0'); sz=4; return true; }
                if (rl == 4 && r[0] == 'r' && r[1] == '1' && r[2] >= '0' && r[2] <= '5' && r[3] == 'd') { reg=10+(r[2]-'0'); sz=4; return true; }
                // 16-bit & 8-bit (for in/out)
                if (rl == 2) {
                    if (r[0]=='a'&&r[1]=='l') { reg=0; sz=1; return true; }
                    if (r[0]=='a'&&r[1]=='x') { reg=0; sz=2; return true; }
                    if (r[0]=='d'&&r[1]=='x') { reg=2; sz=2; return true; }
                }
                return false;
            };
            auto parse_mem_ind = [&](uint8_t& base) -> bool {
                while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
                if (p >= len || s[p] != '(') return false;
                p++;
                uint8_t sz = 0;
                if (!parse_reg(base, sz) || sz != 8) return false;
                while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
                if (p >= len || s[p] != ')') return false;
                p++;
                return true;
            };
            auto emit_rex = [&](bool w, uint8_t reg, uint8_t rm) {
                uint8_t v = 0x40 | (w ? 8 : 0) | ((reg >> 3) ? 4 : 0) | ((rm >> 3) ? 1 : 0);
                if (v != 0x40) out[olen++] = v;
            };
            auto emit_modrm_ind = [&](uint8_t reg_f, uint8_t base) {
                uint8_t b3 = base & 7;
                if (b3 == 5) { // %rbp/%r13 needs disp8=0
                    out[olen++] = (uint8_t)((1 << 6) | ((reg_f & 7) << 3) | 5);
                    out[olen++] = 0;
                } else if (b3 == 4) { // %rsp/%r12 needs SIB
                    out[olen++] = (uint8_t)(((reg_f & 7) << 3) | 4);
                    out[olen++] = 0x24;
                } else {
                    out[olen++] = (uint8_t)(((reg_f & 7) << 3) | b3);
                }
            };
            auto check_end = [&]() -> bool { skip_ws_cmt(); return p == len; };
            auto eat_comma = [&]() -> bool {
                while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
                if (p >= len || s[p] != ',') return false;
                p++; return true;
            };

            skip_ws_cmt();
            if (p == len) return true; // empty / comment-only -> 0 bytes!

            // `.byte 0x0f, 0x0b` (BUG() / ud2)
            if (p + 5 < len && dev_streq_cstr(s + p, 5, ".byte") && (s[p + 5] == ' ' || s[p + 5] == '\t')) {
                uint32_t sp = p + 5;
                while (sp < len && (s[sp] == ' ' || s[sp] == '\t')) sp++;
                if (sp + 10 <= len && dev_streq_cstr(s + sp, 4, "0x0f")) {
                    sp += 4;
                    while (sp < len && (s[sp] == ' ' || s[sp] == '\t' || s[sp] == ',')) sp++;
                    if (sp + 4 <= len && dev_streq_cstr(s + sp, 4, "0x0b")) {
                        p = sp + 4;
                        if (check_end()) { out[0] = 0x0F; out[1] = 0x0B; olen = 2; return true; }
                    }
                }
                return false;
            }

            // Optional `lock` prefix
            bool has_lock = false;
            if (p + 4 < len && dev_streq_cstr(s + p, 4, "lock") &&
                (s[p + 4] == ' ' || s[p + 4] == '\t' || s[p + 4] == ';' || s[p + 4] == '\n')) {
                has_lock = true; p += 4;
                skip_ws_cmt();
            }

            uint32_t ms = p;
            while (p < len && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= '0' && s[p] <= '9'))) p++;
            uint32_t ml = p - ms;
            const char* m = s + ms;
            if (ml == 0) return false;

            // Zero-operand instructions
            if (!has_lock) {
                if (ml == 3 && dev_streq_cstr(m, 3, "ud2") && check_end())    { out[0]=0x0F; out[1]=0x0B; olen=2; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "cli") && check_end())    { out[0]=0xFA; olen=1; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "sti") && check_end())    { out[0]=0xFB; olen=1; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "nop") && check_end())    { out[0]=0x90; olen=1; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "cld") && check_end())    { out[0]=0xFC; olen=1; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "std") && check_end())    { out[0]=0xFD; olen=1; return true; }
                if (ml == 5 && dev_streq_cstr(m, 5, "pause") && check_end())  { out[0]=0xF3; out[1]=0x90; olen=2; return true; }
                if (ml == 5 && dev_streq_cstr(m, 5, "cpuid") && check_end())  { out[0]=0x0F; out[1]=0xA2; olen=2; return true; }
                if (ml == 5 && dev_streq_cstr(m, 5, "rdtsc") && check_end())  { out[0]=0x0F; out[1]=0x31; olen=2; return true; }
                if (ml == 6 && dev_streq_cstr(m, 6, "lfence") && check_end()) { out[0]=0x0F; out[1]=0xAE; out[2]=0xE8; olen=3; return true; }
                if (ml == 6 && dev_streq_cstr(m, 6, "mfence") && check_end()) { out[0]=0x0F; out[1]=0xAE; out[2]=0xF0; olen=3; return true; }
                if (ml == 6 && dev_streq_cstr(m, 6, "sfence") && check_end()) { out[0]=0x0F; out[1]=0xAE; out[2]=0xF8; olen=3; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "rep")) {
                    skip_ws_cmt();
                    if (p + 3 <= len && dev_streq_cstr(s + p, 3, "nop")) {
                        p += 3;
                        if (check_end()) { out[0]=0xF3; out[1]=0x90; olen=2; return true; }
                    }
                    return false;
                }
                // `pushf; pop %r64` / `pushfq; pop %r64`
                if ((ml == 5 && dev_streq_cstr(m, 5, "pushf")) || (ml == 6 && dev_streq_cstr(m, 6, "pushfq"))) {
                    skip_ws_cmt();
                    if (p + 3 < len && dev_streq_cstr(s + p, 3, "pop") && (s[p + 3] == ' ' || s[p + 3] == '\t' || s[p + 3] == 'q')) {
                        p += (s[p + 3] == 'q') ? 4 : 3;
                        uint8_t r = 0, sz = 0;
                        if (parse_reg(r, sz) && sz == 8 && check_end()) {
                            out[olen++] = 0x9C;
                            if (r >= 8) out[olen++] = 0x41;
                            out[olen++] = (uint8_t)(0x58 + (r & 7));
                            return true;
                        }
                    }
                    return false;
                }
                // `push %r64; popf` / `pushq %r64; popfq`
                if ((ml == 4 && dev_streq_cstr(m, 4, "push")) || (ml == 5 && dev_streq_cstr(m, 5, "pushq"))) {
                    uint8_t r = 0, sz = 0;
                    if (parse_reg(r, sz) && sz == 8) {
                        skip_ws_cmt();
                        if (p + 4 <= len && dev_streq_cstr(s + p, 4, "popf")) {
                            p += 4;
                            if (p < len && s[p] == 'q') p++;
                            if (check_end()) {
                                if (r >= 8) out[olen++] = 0x41;
                                out[olen++] = (uint8_t)(0x50 + (r & 7));
                                out[olen++] = 0x9D;
                                return true;
                            }
                        }
                    }
                    return false;
                }
                // Port I/O: inb/inw/inl %dx, %al/%ax/%eax and outb/outw/outl %al/%ax/%eax, %dx
                if (ml == 3 && m[0] == 'i' && m[1] == 'n' && (m[2]=='b'||m[2]=='w'||m[2]=='l')) {
                    uint8_t r1=0, sz1=0, r2=0, sz2=0;
                    if (parse_reg(r1, sz1) && r1==2 && sz1==2 && eat_comma() && parse_reg(r2, sz2) && r2==0 && check_end()) {
                        if (m[2]=='b' && sz2==1) { out[0]=0xEC; olen=1; return true; }
                        if (m[2]=='w' && sz2==2) { out[0]=0x66; out[1]=0xED; olen=2; return true; }
                        if (m[2]=='l' && sz2==4) { out[0]=0xED; olen=1; return true; }
                    }
                    return false;
                }
                if (ml == 4 && m[0] == 'o' && m[1] == 'u' && m[2] == 't' && (m[3]=='b'||m[3]=='w'||m[3]=='l')) {
                    uint8_t r1=0, sz1=0, r2=0, sz2=0;
                    if (parse_reg(r1, sz1) && r1==0 && eat_comma() && parse_reg(r2, sz2) && r2==2 && sz2==2 && check_end()) {
                        if (m[3]=='b' && sz1==1) { out[0]=0xEE; olen=1; return true; }
                        if (m[3]=='w' && sz1==2) { out[0]=0x66; out[1]=0xEF; olen=2; return true; }
                        if (m[3]=='l' && sz1==4) { out[0]=0xEF; olen=1; return true; }
                    }
                    return false;
                }
                // bsf/bsr/popcnt %r, %r
                if ((ml == 3 || ml == 4) && (dev_streq_cstr(m, 3, "bsf") || dev_streq_cstr(m, 3, "bsr"))) {
                    uint8_t rs=0, szs=0, rd=0, szd=0;
                    if (parse_reg(rs, szs) && eat_comma() && parse_reg(rd, szd) && szs==szd && (szs==4||szs==8) && check_end()) {
                        emit_rex(szs==8, rd, rs);
                        out[olen++] = 0x0F;
                        out[olen++] = (m[2] == 'f') ? 0xBC : 0xBD;
                        out[olen++] = (uint8_t)(0xC0 | ((rd & 7) << 3) | (rs & 7));
                        return true;
                    }
                    return false;
                }
                if ((ml == 7) && (dev_streq_cstr(m, 7, "popcntl") || dev_streq_cstr(m, 7, "popcntq"))) {
                    uint8_t rs=0, szs=0, rd=0, szd=0;
                    uint8_t want = (m[6] == 'q') ? 8 : 4;
                    if (parse_reg(rs, szs) && eat_comma() && parse_reg(rd, szd) && szs==want && szd==want && check_end()) {
                        out[olen++] = 0xF3;
                        emit_rex(want==8, rd, rs);
                        out[olen++] = 0x0F; out[olen++] = 0xB8;
                        out[olen++] = (uint8_t)(0xC0 | ((rd & 7) << 3) | (rs & 7));
                        return true;
                    }
                    return false;
                }
            }

            // [lock] btq/btsq/btrq/btcq %r64, (%r64)
            if ((ml == 3 && dev_streq_cstr(m, 3, "btq")) ||
                (ml == 4 && (dev_streq_cstr(m, 4, "btsq") || dev_streq_cstr(m, 4, "btrq") || dev_streq_cstr(m, 4, "btcq")))) {
                uint8_t rs=0, sz=0, base=0;
                if (parse_reg(rs, sz) && sz == 8 && eat_comma() && parse_mem_ind(base) && check_end()) {
                    if (has_lock) out[olen++] = 0xF0;
                    emit_rex(true, rs, base);
                    out[olen++] = 0x0F;
                    out[olen++] = (ml == 3) ? 0xA3 : ((m[2]=='s') ? 0xAB : ((m[2]=='r') ? 0xB3 : 0xBB));
                    emit_modrm_ind(rs, base);
                    return true;
                }
                return false;
            }
            // [lock] xadd{l,q} / cmpxchg{l,q} / xchg{l,q} %r, (%r)
            if ((ml == 5 && (dev_streq_cstr(m, 5, "xaddl") || dev_streq_cstr(m, 5, "xaddq") ||
                             dev_streq_cstr(m, 5, "xchgl") || dev_streq_cstr(m, 5, "xchgq"))) ||
                (ml == 8 && (dev_streq_cstr(m, 8, "cmpxchgl") || dev_streq_cstr(m, 8, "cmpxchgq")))) {
                uint8_t want = (m[ml - 1] == 'q') ? 8 : 4;
                uint8_t rs=0, sz=0, base=0;
                if (parse_reg(rs, sz) && sz == want && eat_comma() && parse_mem_ind(base) && check_end()) {
                    if (has_lock) out[olen++] = 0xF0;
                    emit_rex(want == 8, rs, base);
                    if (ml == 8) { out[olen++] = 0x0F; out[olen++] = 0xB1; }
                    else if (m[1] == 'a') { out[olen++] = 0x0F; out[olen++] = 0xC1; }
                    else { out[olen++] = 0x87; }
                    emit_modrm_ind(rs, base);
                    return true;
                }
                return false;
            }
            // [lock] inc{l,q} / dec{l,q} (%r)
            if (ml == 4 && (dev_streq_cstr(m, 4, "incl") || dev_streq_cstr(m, 4, "incq") ||
                            dev_streq_cstr(m, 4, "decl") || dev_streq_cstr(m, 4, "decq"))) {
                uint8_t base=0;
                if (parse_mem_ind(base) && check_end()) {
                    if (has_lock) out[olen++] = 0xF0;
                    emit_rex(m[3] == 'q', 0, base);
                    out[olen++] = 0xFF;
                    emit_modrm_ind((m[0] == 'i') ? 0 : 1, base);
                    return true;
                }
                return false;
            }
            // [lock] add/sub/and/or/xor{l,q} %r, (%r)
            if ((ml == 4 && (dev_streq_cstr(m, 4, "addl") || dev_streq_cstr(m, 4, "addq") ||
                             dev_streq_cstr(m, 4, "subl") || dev_streq_cstr(m, 4, "subq") ||
                             dev_streq_cstr(m, 4, "andl") || dev_streq_cstr(m, 4, "andq") ||
                             dev_streq_cstr(m, 4, "xorl") || dev_streq_cstr(m, 4, "xorq"))) ||
                (ml == 3 && (dev_streq_cstr(m, 3, "orl") || dev_streq_cstr(m, 3, "orq")))) {
                uint8_t want = (m[ml - 1] == 'q') ? 8 : 4;
                uint8_t rs=0, sz=0, base=0;
                if (parse_reg(rs, sz) && sz == want && eat_comma() && parse_mem_ind(base) && check_end()) {
                    if (has_lock) out[olen++] = 0xF0;
                    emit_rex(want == 8, rs, base);
                    uint8_t opc = (m[0]=='a' && m[1]=='d') ? 0x01 :
                                  (m[0]=='s') ? 0x29 :
                                  (m[0]=='a') ? 0x21 :
                                  (m[0]=='o') ? 0x09 : 0x31;
                    out[olen++] = opc;
                    emit_modrm_ind(rs, base);
                    return true;
                }
                return false;
            }
            return false;
        };

        uint8_t raw_b[16]; uint8_t raw_len = 0;
        if (!is_goto && try_encode_simple_asm(inst, ipos, raw_b, raw_len)) {
            if (raw_len > 0) a.raw_bytes(raw_b, raw_len);
        } else {
            uint32_t aoff = tu_alloc_asm_text(*env, ipos + 1);
            if (aoff != UINT32_MAX) {
                for (uint32_t k = 0; k < ipos; k++) env->asm_text[aoff + k] = inst[k];
                env->asm_text[aoff + ipos] = '\0';
                a.inline_asm(aoff, ipos);
            }
        }

        // 8. Capture `=@cc*` flag outputs IMMEDIATELY (before any instruction can modify EFLAGS!)
        for (int i = 0; i < n_ops; i++) {
            const AsmOp& op = ops[i];
            if (op.is_output && op.kind == 5) {
                a.setcc(op.cc_code, R11);
                a.mov_mr64(RBP, op.val_slot, R11);
            }
        }

        // 9. Spill all register outputs to their val_slots
        for (int i = 0; i < n_ops; i++) {
            const AsmOp& op = ops[i];
            if (op.is_output && op.kind == 0 && !op.is_reg_var) {
                a.mov_mr64(RBP, op.val_slot, op.reg);
            }
        }

        // 10. Restore callee-saved registers!
        for (int r = 0; r < 5; r++) {
            if (touch_mask & (1u << CALLEE_R[r])) {
                a.mov_rm64(CALLEE_R[r], RBP, csave_slot[r]);
            }
        }

        // 11. Write all register / cc_flag outputs back to their C lvalues!
        for (int i = 0; i < n_ops; i++) {
            const AsmOp& op = ops[i];
            if (op.is_reg_var) continue;
            if (op.is_output && (op.kind == 0 || op.kind == 5) && op.addr_slot != 0) {
                a.mov_rm64(RAX, RBP, op.val_slot);
                a.mov_rm64(RCX, RBP, op.addr_slot);
                emit_store(op.expr_tid, RCX, 0, op.addr_space);
            }
        }

        cur = saved_cur;
        cur.pos = after_semi;
    }

    // O(1) inline fast-reject for obviously-runtime `if (cond)` expressions (avoids ABI call to is_range_const_bool!)
    __device__ __forceinline__ bool if_cond_maybe_const(uint32_t cs, uint32_t ce) const {
        peel_outer_parens(cs, ce);
        uint32_t n = ce - cs;
        if (n == 0) return false;
        if (n == 1) {
            uint8_t k0 = __ldg(cur.kinds + cs);
            if (k0 == TK_INT || k0 == TK_CHAR) return true;
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + cs), cur.src + __ldg(cur.offs + cs), __ldg(cur.lens + cs));
                if (li >= 0) return (sc->locals[li].kind == 3) || (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1);
                return true;
            }
            return false;
        }
        if (n == 2) {
            uint8_t k0 = __ldg(cur.kinds + cs);
            if (k0 == TK_STAR) return false;
            if (k0 == TK_BANG) {
                uint8_t k1 = __ldg(cur.kinds + cs + 1u);
                if (k1 == TK_IDENT) {
                    int32_t li = find_local(__ldg(cur.vals + cs + 1u), cur.src + __ldg(cur.offs + cs + 1u), __ldg(cur.lens + cs + 1u));
                    if (li >= 0) return (sc->locals[li].kind == 3) || (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1);
                }
                return true;
            }
        }
        if (n == 3 && __ldg(cur.kinds + cs) == TK_IDENT) {
            uint8_t k1 = __ldg(cur.kinds + cs + 1u);
            if (k1 == TK_ARROW || k1 == TK_DOT) return false;
            if (k1 >= TK_LT && k1 <= TK_NE) {
                int32_t li = find_local(__ldg(cur.vals + cs), cur.src + __ldg(cur.offs + cs), __ldg(cur.lens + cs));
                if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind == 0) return false;
            }
        }
        // Fast-reject `!p->field`, `p->field == x`, `a[i] == x` (100% runtime in both C99 and kernel!)
        if (n == 4 && __ldg(cur.kinds + cs) == TK_BANG && __ldg(cur.kinds + cs + 1u) == TK_IDENT) {
            uint8_t k2 = __ldg(cur.kinds + cs + 2u);
            if (k2 == TK_ARROW || k2 == TK_DOT) return false;
        }
        if (n == 5 && __ldg(cur.kinds + cs) == TK_IDENT) {
            uint8_t k1 = __ldg(cur.kinds + cs + 1u);
            uint8_t k3 = __ldg(cur.kinds + cs + 3u);
            if ((k1 == TK_ARROW || k1 == TK_DOT) && k3 >= TK_LT && k3 <= TK_NE) return false;
        }
        // In pure-C99 non-kernel builds, skip full recursive is_range_const_bool on multi-clause runtime expressions
        // unless they contain a standalone boolean literal (`0`/`1`), `sizeof`/`__builtin_constant_p`, `int cmp int`,
        // or a known-const local (checked in O(1) via 64-bit const_local_bloom)!
        if (!is_kernel_model() && (!has_any_const_local || num_const_locals <= 64u) && n >= 4u) {
            uint64_t bloom = has_any_const_local ? const_local_bloom : 0ULL;
            for (uint32_t p = cs; p < ce; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_IDENT) {
                    uint64_t ih = __ldg(cur.vals + p);
                    if (bloom != 0ULL && (bloom & (1ULL << (ih & 63u)))) return true;
                    if (ih == decl_fnv1a_cstr("__builtin_strcmp")) return true;
                }
                if (k == TK_TYPEOF && (env->compile_flags & CF_AARCH64)) return true;
                if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_CONSTANT_P ||
                    k == TK_BUILTIN_CHOOSE_EXPR || k == TK_GENERIC || k == TK_BUILTIN_OFFSETOF) {
                    return true;
                }
                if (k == TK_INT || k == TK_CHAR) {
                    uint8_t pk = (p > cs) ? __ldg(cur.kinds + p - 1u) : TK_LPAREN;
                    uint8_t nk = (p + 1u < ce) ? __ldg(cur.kinds + p + 1u) : TK_RPAREN;
                    if ((pk == TK_LPAREN || pk == TK_BANG || pk == TK_LAND || pk == TK_LOR) &&
                        (nk == TK_RPAREN || nk == TK_LAND || nk == TK_LOR)) {
                        return true;
                    }
                    if (p + 2u < ce && nk >= TK_LT && nk <= TK_NE) {
                        uint8_t k2 = __ldg(cur.kinds + p + 2u);
                        if (k2 == TK_INT || k2 == TK_CHAR) return true;
                    }
                }
            }
            return false;
        }
        return true;
    }

    // Outlined `switch (expr) stmt` handler (keeps gen_stmt compact in L1I!)
    __device__ __noinline__ void gen_stmt_switch(int depth) {
        cur.pos++;
        if ((env->compile_flags & CF_AARCH64) &&
            (switch_depth>=FC_MAX_SWITCHES || loop_depth>=FC_MAX_LOOPS)) {
            err_code=-115;
            cur.pos=cur.end;
            return;
        }
        if (cur.kind() == TK_LPAREN) {
            uint32_t cond_s = cur.pos + 1;
            uint32_t save_lp = cur.pos;
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            uint32_t cond_e = (cur.pos > cond_s) ? (cur.pos - 1) : cond_s;
            int64_t sw_val = 0;
            if (cur.kind() == TK_LBRACE && if_cond_maybe_const(cond_s, cond_e) && is_range_pure_const(cond_s, cond_e, sw_val)) {
                uint32_t body_lbrace = cur.pos;
                uint32_t body_rbrace = (cur.ts->d_match[body_lbrace] != UINT32_MAX && cur.ts->d_match[body_lbrace] < cur.end)
                                       ? cur.ts->d_match[body_lbrace] : cur.end;
                uint32_t match_pos = UINT32_MAX, def_pos = UINT32_MAX;
                uint32_t p = body_lbrace + 1;
                int bdep = 0;
                while (p < body_rbrace) {
                    uint8_t tk = cur.kinds[p];
                    if (tk == TK_LBRACE) { bdep++; p++; continue; }
                    if (tk == TK_RBRACE) { if (bdep > 0) bdep--; p++; continue; }
                    if (bdep == 0 && tk == TK_CASE) {
                        TokCursor cc{cur.ts, p + 1, body_rbrace, cur.dscr};
                        int64_t cv = parse_const_expr(cc, *env, 0);
                        int64_t cv_hi = cv;
                        if (cc.match(TK_ELLIPSIS)) cv_hi = parse_const_expr(cc, *env, 0);
                        cc.match(TK_COLON);
                        if (sw_val >= cv && sw_val <= cv_hi && match_pos == UINT32_MAX) match_pos = cc.pos;
                        p = cc.pos;
                        continue;
                    }
                    if (bdep == 0 && tk == TK_DEFAULT) {
                        p++;
                        if (p < body_rbrace && cur.kinds[p] == TK_COLON) p++;
                        if (def_pos == UINT32_MAX) def_pos = p;
                        continue;
                    }
                    p++;
                }
                uint32_t pick = (match_pos != UINT32_MAX) ? match_pos : def_pos;
                uint32_t b_start = num_breaks;
                if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, num_conts, true, num_locals};
                if (pick != UINT32_MAX) {
                    TokCursor saved = cur;
                    cur.pos = pick;
                    cur.end = body_rbrace;
                    push_scope();
                    bool broke = false;
                    while (cur.pos < cur.end && !broke) {
                        uint8_t nk = cur.kind();
                        if (nk == TK_CASE || nk == TK_DEFAULT) {
                            if (num_breaks > b_start) { broke = true; break; }
                            if (nk == TK_CASE) {
                                cur.pos++; parse_const_expr(cur, *env, 0);
                                if (cur.match(TK_ELLIPSIS)) parse_const_expr(cur, *env, 0);
                                cur.match(TK_COLON);
                            } else { cur.pos++; cur.match(TK_COLON); }
                            continue;
                        }
                        if (nk == TK_BREAK) { cur.pos++; cur.match(TK_SEMI); broke = true; break; }
                        uint32_t bf = cur.pos;
                        uint32_t r_before = num_rets;
                        if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                        else gen_stmt(depth + 1);
                        if (num_breaks > b_start || num_rets > r_before) {
                            uint8_t after_k = cur.kind();
                            if (after_k == TK_CASE || after_k == TK_DEFAULT || after_k == TK_RBRACE) { broke = true; break; }
                        }
                        if (cur.pos == bf) cur.pos++;
                    }
                    pop_scope();
                    cur = saved;
                }
                if (loop_depth > 0) loop_depth--;
                uint32_t exit_pos = a.pos;
                for (uint32_t bi = b_start; bi < num_breaks; bi++) a.patch_branch(sc->break_patches[bi], exit_pos);
                num_breaks = b_start;
                cur.pos = (body_rbrace < cur.end) ? (body_rbrace + 1) : cur.end;
                stmt_terminated = false;
                return;
            }
            cur.pos = save_lp;
        }
        cur.match(TK_LPAREN);
        ExprVal ev = gen_expr(depth + 1);
        cur.match(TK_RPAREN);
        uint32_t etid = ty_int_promote(*env, ty_decay(*env, ev.type_id));
        emit_cast(ev.type_id, etid);
        if ((env->compile_flags & CF_AARCH64) && env->types[etid].size==4) {
            if (env->types[etid].is_unsigned) a.mov_rr32(RAX,RAX);
            else a.movsxd_rr(RAX,RAX);
        }
        int32_t slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, slot, RAX);

        uint32_t j_disp = a.jmp_rel32();
        uint32_t b_start = num_breaks;
        uint32_t c_start = num_cases;

        if (switch_depth < FC_MAX_SWITCHES) {
            sc->switches[switch_depth++] = {j_disp, c_start, 0, -1, b_start, etid, slot};
        }
        if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, num_conts, true, num_locals};

        invalidate_mutated_locals(cur.pos, cur.end);
#ifdef GPUCC_ARCH_D_ONLY
        if (par_desc && par_desc->mode == PAR_SWITCH && !par_desc->skel_ok &&
            !inline_depth && cur.pos == par_desc->split_lbrace &&
            !has_any_cleanup && num_locals < FC_MAX_LOCALS && switch_depth > 0 && loop_depth > 0) {
            push_scope();
            if (par_desc->seq_start_tok > par_desc->split_lbrace + 1u) {
                TokCursor saved_sw = cur;
                cur.pos = par_desc->split_lbrace + 1u;
                cur.end = par_desc->seq_start_tok;
                while (cur.pos < cur.end && cur.kind() != TK_EOF) {
                    uint32_t bf = cur.pos;
                    if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                    else gen_stmt(depth + 1);
                    if (cur.pos == bf) cur.pos++;
                }
                cur = saved_sw;
                invalidate_mutated_locals(par_desc->seq_start_tok, par_desc->split_rbrace);
            }
            branch_depth++;
            snapshot_par_state(*par_desc);
            branch_depth--;
            par_desc->hole_ir_pos = a.pos;
            par_desc->sw_j_disp = j_disp;
            par_desc->sw_expr_slot = slot;
            par_desc->sw_expr_tid = etid;
            bool has_ol = false;
            for (int32_t li = (int32_t)loop_depth - 2; li >= 0; li--) {
                if (!sc->loops[li].is_switch) { has_ol = true; break; }
            }
            par_desc->has_outer_loop = has_ol ? 1u : 0u;
            uint32_t d_brk = a.jmp_rel32();
            if (num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = d_brk;
            uint32_t d_cnt = a.jmp_rel32();
            if (has_ol && num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = d_cnt;
            uint32_t d_ret = a.jmp_rel32();
            if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = d_ret;
            par_desc->suffix_skel_pos = a.pos;
            par_desc->skel_ok = (!has_any_cleanup && num_locals < FC_MAX_LOCALS) ? 1u : 0u;
            pop_scope(false);
            cur.pos = (par_desc->split_rbrace < cur.end) ? (par_desc->split_rbrace + 1u) : cur.end;
            if (loop_depth > 0) loop_depth--;
            if (switch_depth > 0) {
                SwitchFrame sf = sc->switches[--switch_depth];
                num_cases = sf.case_start;
            }
            uint32_t exit_pos = a.pos;
            par_desc->skel_brk_pos = exit_pos;
            for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
            num_breaks = b_start;
            stmt_terminated = false;
            return;
        }
#endif
        branch_depth++;
        gen_stmt(depth + 1);
        branch_depth--;

        if (loop_depth > 0) loop_depth--;
        uint32_t j_after_body = a.jmp_rel32();

        a.patch_branch(j_disp, a.pos);
        bool exhaustive=false;
        if (switch_depth > 0) {
            SwitchFrame sf = sc->switches[--switch_depth];
            // A default covers unmatched values. An explicit break still
            // provides a path from this switch to the enclosing case.
            exhaustive = (env->compile_flags & CF_AARCH64) && stmt_terminated &&
                         sf.default_pos>=0 && num_breaks==b_start;
            a.mov_rm64(RAX, RBP, sf.expr_slot);
            for (uint32_t i = sf.case_start; i < sf.case_start + sf.case_count; i++) {
                const SwitchCaseRec& cr = sc->cases[i];
#ifdef GPUCC_ARCH_D_ONLY
                // Unsigned (x - lo) <= span handles signed ranges across
                // zero as well as unsigned ranges above INT64_MAX.
                if ((env->compile_flags & CF_AARCH64) && cr.has_upper) {
                    uint64_t span=uint64_t(sc->cases[++i].val)-uint64_t(cr.val);
                    a.mov_rr64(RCX,RAX);
                    if (cr.val) {
                        a.mov_ri64(R11,uint64_t(cr.val));
                        a.sub_rr64(RCX,R11);
                    }
                    if (span<=INT32_MAX) a.cmp_ri64(RCX,int32_t(span));
                    else {
                        a.mov_ri64(R11,span);
                        a.cmp_rr64(RCX,R11);
                    }
                    uint32_t hit=a.jcc_rel32(CC_BE);
                    a.patch_branch(hit,cr.target_pos);
                    continue;
                }
#endif
                if (cr.val >= -2147483648LL && cr.val <= 2147483647LL) {
                    a.cmp_ri64(RAX, (int32_t)cr.val);
                } else {
                    a.mov_ri64(RCX, (uint64_t)cr.val);
                    a.cmp_rr64(RAX, RCX);
                }
                uint32_t jm = a.jcc_rel32(CC_E);
                a.patch_branch(jm, cr.target_pos);
            }
            if (sf.default_pos >= 0) {
                uint32_t jd = a.jmp_rel32();
                a.patch_branch(jd, (uint32_t)sf.default_pos);
            }
            num_cases = sf.case_start;
        }

        uint32_t exit_pos = a.pos;
        a.patch_branch(j_after_body, exit_pos);
        for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
        num_breaks = b_start;
        stmt_terminated = exhaustive;
    }

    // ---- Statement Codegen ----
    // Only fold immutable conditions. A local variable may change on
    // the back edge, even when its initial value is known.
    __device__ bool take_true_loop_condition(unsigned delimiter) {
        if (!(env->compile_flags & CF_AARCH64) || cur.kind(1)!=delimiter) return false;
        if (cur.kind()==TK_IDENT) {
            auto h=cur.tok_val();
            auto name=cur.tok_str();
            auto len=cur.tok_len();
            int local=find_local(h,name,len);
            if (local>=0) {
                if (sc->locals[local].kind!=3 || !sc->locals[local].enum_val) return false;
            } else {
                int sid=tu_find_sym(*env,cur.src,env->sym_hash,h,name,len);
                if (sid<0 || env->syms[sid].kind!=SYM_ENUMVAL || !env->syms[sid].val) return false;
            }
        } else if (cur.kind()!=TK_INT || !cur.tok_val()) return false;
        ++cur.pos;
        return true;
    }

    __device__ __noinline__ void gen_stmt(int depth) {
        stmt_terminated = false;
        if (depth > 128 || cur.pos >= cur.end) {
            if (depth>128 && (env->compile_flags & CF_AARCH64)) err_code=-115;
            return;
        }
        uint8_t k = cur.kind();

        if (k == TK_SEMI) { cur.pos++; return; }
        if (k == TK_STATIC_ASSERT) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN); cur.match(TK_SEMI); return;
        }
        // O(1) fast-path for large side-effect-free `(void)(<pure compile-time expr>);`
        // statements such as Linux `BUILD_BUG_ON(HWEIGHT64(GENMASK(...)))` (up to 180 KB each).
        if (k == TK_LPAREN && cur.ts->d_match) {
            uint32_t end_rp = __ldg(cur.ts->d_match + cur.pos);
            if (end_rp != UINT32_MAX && end_rp >= cur.pos + 35u &&
                end_rp + 1u < cur.end && __ldg(cur.kinds + end_rp + 1u) == TK_SEMI) {
                uint32_t s = cur.pos, e = end_rp + 1u;
                while (s + 4u < e && __ldg(cur.kinds + s) == TK_LPAREN &&
                       __ldg(cur.ts->d_match + s) == e - 1u) {
                    ++s; --e;
                }
                if (s + 3u < e && __ldg(cur.kinds + s) == TK_LPAREN &&
                    __ldg(cur.kinds + s + 1u) == TK_VOID &&
                    __ldg(cur.kinds + s + 2u) == TK_RPAREN) {
                    bool pure = true;
                    const uint32_t* dm = cur.ts->d_match;
                    for (uint32_t q = s + 3u; q < e; ++q) {
                        uint8_t tk = __ldg(cur.kinds + q);
                        if (tk == TK_BUILTIN_CONSTANT_P || tk == TK_BUILTIN_TYPES_COMPAT ||
                            tk == TK_BUILTIN_OFFSETOF) {
                            if (q + 2u >= e || __ldg(cur.kinds + q + 1u) != TK_LPAREN) { pure = false; break; }
                            uint32_t rp = __ldg(dm + q + 1u);
                            if (rp == UINT32_MAX || rp >= e) { pure = false; break; }
                            q = rp;
                            continue;
                        }
                        if (tk == TK_SIZEOF || tk == TK_ALIGNOF || tk == TK_TYPEOF) {
                            if (q + 2u >= e || __ldg(cur.kinds + q + 1u) != TK_LPAREN) { pure = false; break; }
                            uint32_t rp = __ldg(dm + q + 1u);
                            if (rp == UINT32_MAX || rp >= e) { pure = false; break; }
                            // O(1) skip for `sizeof(struct { _Static_assert(...); })`; otherwise verify
                            // no `[` (rules out C99 VLA runtime evaluation inside sizeof/typeof).
                            if (tk == TK_SIZEOF && q + 5u < rp &&
                                __ldg(cur.kinds + q + 2u) == TK_STRUCT &&
                                __ldg(cur.kinds + q + 3u) == TK_LBRACE &&
                                __ldg(dm + q + 3u) == rp - 1u &&
                                __ldg(cur.kinds + q + 4u) == TK_STATIC_ASSERT &&
                                is_static_assert_only_struct_dev(cur.kinds, dm, q + 3u, rp - 1u)) {
                                q = rp;
                                continue;
                            }
                            bool has_vla_cand = false;
                            for (uint32_t u = q + 2u; u < rp; ++u) {
                                uint8_t uk = __ldg(cur.kinds + u);
                                if (uk == TK_INC || uk == TK_DEC || uk == TK_ASM ||
                                    (uk >= TK_ASSIGN && uk <= TK_OR_ASSIGN)) {
                                    has_vla_cand = true;
                                    break;
                                }
                                if (uk == TK_LBRACK || uk == TK_LBRACE) {
                                    // Allow inner `sizeof(struct { _Static_assert(...); })` without scanning it
                                    if (uk == TK_LBRACE && u >= q + 4u &&
                                        __ldg(cur.kinds + u - 1u) == TK_STRUCT &&
                                        __ldg(cur.kinds + u - 2u) == TK_LPAREN &&
                                        __ldg(cur.kinds + u - 3u) == TK_SIZEOF) {
                                        uint32_t irb = __ldg(dm + u);
                                        if (irb != UINT32_MAX && irb < rp &&
                                            is_static_assert_only_struct_dev(cur.kinds, dm, u, irb)) {
                                            u = irb;
                                            continue;
                                        }
                                    }
                                    has_vla_cand = true;
                                    break;
                                }
                            }
                            if (has_vla_cand) { pure = false; break; }
                            q = rp;
                            continue;
                        }
                        if (tk == TK_INT || tk == TK_CHAR || tk == TK_FLOAT ||
                            tk == TK_LPAREN || tk == TK_RPAREN ||
                            tk == TK_PLUS || tk == TK_MINUS || tk == TK_TILDE || tk == TK_BANG ||
                            tk == TK_AMP || tk == TK_CARET || tk == TK_PIPE ||
                            tk == TK_SHL || tk == TK_SHR ||
                            (tk >= TK_LT && tk <= TK_NE) ||
                            tk == TK_LAND || tk == TK_LOR || tk == TK_QUEST || tk == TK_COLON || tk == TK_COMMA ||
                            tk == TK_VOID || tk == TK_BOOL || tk == TK_CHAR_KW || tk == TK_SHORT ||
                            tk == TK_INT_KW || tk == TK_LONG || tk == TK_SIGNED || tk == TK_UNSIGNED ||
                            tk == TK_CONST || tk == TK_STRUCT || tk == TK_UNION || tk == TK_ENUM ||
                            tk == TK_BUILTIN_CHOOSE_EXPR || tk == TK_BUILTIN_EXPECT ||
                            (tk >= TK_BUILTIN_BSWAP16 && tk <= TK_BUILTIN_POPCOUNTLL) ||
                            tk == TK_BUILTIN_FFS || tk == TK_BUILTIN_FFSLL) {
                            continue;
                        }
                        if (tk == TK_STAR) {
                            // Binary multiply by integer literal (never unary pointer dereference).
                            bool prev_int = (q > s + 3u && __ldg(cur.kinds + q - 1u) == TK_INT);
                            bool next_int = (q + 1u < e && __ldg(cur.kinds + q + 1u) == TK_INT);
                            if (prev_int || next_int) continue;
                            pure = false; break;
                        }
                        if (tk == TK_IDENT) {
                            // Only typedefs (for casts like `(u64)`) and enum constants (never calls or variables).
                            if (q + 1u < e && __ldg(cur.kinds + q + 1u) == TK_LPAREN) { pure = false; break; }
                            uint64_t vh = cur.vals[q];
                            const char* vn = cur.src + cur.offs[q];
                            uint32_t vl = cur.lens[q];
                            if (find_local(vh, vn, vl) >= 0) { pure = false; break; }
                            int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, vh, vn, vl);
                            if (sid >= 0 && (env->syms[sid].kind == SYM_TYPEDEF || env->syms[sid].kind == SYM_ENUMVAL))
                                continue;
                            pure = false; break;
                        }
                        pure = false;
                        break;
                    }
                    if (pure) {
                        cur.pos = end_rp + 2u;
                        return;
                    }
                }
            }
        }
        if (k == TK_ASM) {
            if constexpr (ENABLE_INLINE_ASM) {
                uint64_t pt_asm0 = prof ? clock64() : 0ULL;
                gen_inline_asm(depth + 1);
                if (prof) { prof->clk_asm += (clock64() - pt_asm0); prof->cnt_asm++; }
            } else {
                if (env->compile_flags & CF_AARCH64) err_code = -102;
                cur.pos++;
                while (cur.pos < cur.end && (cur.kind() == TK_VOLATILE || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO)) cur.pos++;
                if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                cur.match(TK_SEMI);
            }
            return;
        }

        // Compound block { ... } with unreachable-after-return dead-code elimination!
        if (k == TK_LBRACE) {
#ifdef GPUCC_ARCH_D_ONLY
            uint32_t lbrace_pos = cur.pos;
#endif
            cur.pos++;
            push_scope();
            bool block_dead = false;
            bool seen_case = false, seen_statement = false;
            while (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
                if ((env->warnings.enabled & AW_FALLTHROUGH) && switch_depth &&
                    (cur.kind()==TK_CASE || cur.kind()==TK_DEFAULT)) {
                    // Adjacent labels are consumed together by gen_stmt.
                    // A break, return or goto marks the previous block dead.
                    if (seen_case && !block_dead) {
                        bool annotated=false;
                        if (cur.pos>=6 && cur.kinds[cur.pos-1]==TK_SEMI &&
                            cur.kinds[cur.pos-2]==TK_RPAREN && cur.kinds[cur.pos-3]==TK_RPAREN &&
                            cur.kinds[cur.pos-4]==TK_IDENT && cur.kinds[cur.pos-5]==TK_LPAREN &&
                            cur.kinds[cur.pos-6]==TK_LPAREN && cur.pos>=7 && cur.kinds[cur.pos-7]==TK_ATTRIBUTE) {
                            uint64_t h=cur.vals[cur.pos-4];
                            annotated=h==decl_fnv1a_cstr("fallthrough") || h==decl_fnv1a_cstr("__fallthrough__");
                        }
                        if (!annotated) warnings |= AW_FALLTHROUGH;
                    }
                    seen_case=true;
                }
#ifdef GPUCC_ARCH_D_ONLY
                if (par_desc && par_desc->mode == PAR_SEQ && !par_desc->skel_ok &&
                    !inline_depth && lbrace_pos == par_desc->split_lbrace && cur.pos == par_desc->seq_start_tok) {
                    bool skip_kern_bool = false;
                    if (is_kernel_model() && has_any_const_local &&
                        (par_desc->seq_end_tok - par_desc->seq_start_tok) < 3000u) {
                        uint32_t nchk = (num_const_locals <= 64u) ? num_const_locals : num_locals;
                        for (uint32_t ci = 0; ci < nchk; ci++) {
                            uint32_t li = (num_const_locals <= 64u) ? sc->const_local_list[ci] : ci;
                            if (li < num_locals && sc->locals[li].known_kind == 1 &&
                                env->types[sc->locals[li].type_id].kind == TY_BOOL) {
                                skip_kern_bool = true;
                                break;
                            }
                        }
                    }
                    if (!skip_kern_bool && !block_dead && !has_any_cleanup && num_locals < FC_MAX_LOCALS && switch_depth == 0) {
                        invalidate_mutated_locals(par_desc->seq_start_tok, par_desc->seq_end_tok);
                        snapshot_par_state(*par_desc);
                        par_desc->hole_ir_pos = a.pos;
                        par_desc->sw_j_disp = UINT32_MAX;
                        bool has_ol = (loop_depth > 0);
                        par_desc->has_outer_loop = has_ol ? 1u : 0u;
                        uint32_t d_brk = a.jmp_rel32();
                        if (has_ol && num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = d_brk;
                        uint32_t d_cnt = a.jmp_rel32();
                        if (has_ol && num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = d_cnt;
                        uint32_t d_ret = a.jmp_rel32();
                        if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = d_ret;
                        par_desc->suffix_skel_pos = a.pos;
                        par_desc->skel_brk_pos = a.pos;
                        par_desc->skel_ok = 1;
                        cur.pos = par_desc->seq_end_tok;
                        stmt_terminated = false;
                        block_dead = false;
                        continue;
                    }
                }
#endif
                uint32_t before = cur.pos;
                if (block_dead) {
                    uint8_t dk = cur.kind();
                    if ((dk == TK_IDENT && cur.kind(1) == TK_COLON) || dk == TK_CASE || dk == TK_DEFAULT) {
                        block_dead = false;
                    } else {
                        // Check if this skipped statement (including do/while/for/if/switch/block!) contains ANY internal C label!
                        // Critical for `goto inside; do { ... inside: ... } while (...);` (Linux fs/namei.c `hashlen_string`)!
                        uint32_t save_p = cur.pos;
                        skip_dead_stmt(0);
                        uint32_t probe_end = cur.pos;
                        cur.pos = save_p;
                        bool has_inner_lbl = range_has_label(save_p, probe_end);
                        if (!has_inner_lbl && switch_depth > 0) {
                            for (uint32_t p = save_p; p < probe_end; p++) {
                                if (cur.kinds[p] == TK_CASE || cur.kinds[p] == TK_DEFAULT) { has_inner_lbl = true; break; }
                            }
                        }
                        if (!has_inner_lbl) {
                            cur.pos = probe_end;
                            if (cur.pos == before) cur.pos++;
                            continue;
                        }
                        block_dead = false;
                    }
                }
                if (is_local_or_global_type_start()) {
                    if (seen_statement) warnings |= env->warnings.enabled & AW_DECL_AFTER;
                    gen_local_decl(depth + 1);
                    stmt_terminated = false;
                } else {
                    seen_statement = true;
                    gen_stmt(depth + 1);
                    if (stmt_terminated) block_dead = true;
                }
                if (cur.pos == before) cur.pos++; // progress guarantee
            }
            pop_scope(!block_dead);
            cur.match(TK_RBRACE);
            stmt_terminated = block_dead;
            return;
        }

        // Labels (`ident:`), `case expr [ ... expr2 ]:`, and `default:`
        // Handled iteratively so 200 stacked `case` labels in FFmpeg/Linux use ZERO recursion stack!
        if ((k == TK_IDENT && cur.kind(1) == TK_COLON) || k == TK_CASE || k == TK_DEFAULT) {
            invalidate_mutated_locals(cur.pos, cur.end);
            while (cur.pos < cur.end) {
                uint8_t lk = cur.kind();
                if (lk == TK_IDENT && cur.kind(1) == TK_COLON) {
                    uint64_t lh = cur.tok_val();
                    uint32_t lo_raw = cur.tok_off(), ll = cur.tok_len();
                    uint32_t lo = tag_cur_off(lo_raw);
                    bool dup_lbl = false;
                    for (uint32_t li = 0; li < num_labels; li++) {
                        if (sc->labels[li].inline_id == cur_inline_id && sc->labels[li].hash == lh && sc->labels[li].len == ll &&
                            dev_streq(tu_str_ptr(*env, cur.src, sc->labels[li].off), sc->labels[li].len, cur.src + lo_raw, ll)) {
                            dup_lbl = true; break;
                        }
                    }
                    if (num_labels < FC_MAX_LABELS) {
                        sc->labels[num_labels++] = {lh, lo, ll, a.pos, cur_inline_id};
                    } else if (env->compile_flags & CF_AARCH64) err_code = -115;
                    if (!dup_lbl) a.clabel(lo, ll, cur_inline_id);
                    // A label may be a backward goto target: invalidate ONLY locals mutated after this label!
                    invalidate_mutated_locals(cur.pos, cur.end);
                    cur.pos += 2;
                    continue;
                }
                if (lk == TK_CASE) {
                    cur.pos++;
                    int64_t val = parse_const_expr(cur, *env, 0);
                    int64_t val_hi = val;
                    if (cur.match(TK_ELLIPSIS)) {
                        // GNU C case range: `case lo ... hi:` (used in Linux kernel & FFmpeg!)
                        val_hi = parse_const_expr(cur, *env, 0);
                        if (!(env->compile_flags & CF_AARCH64) && val_hi >= val &&
                            uint64_t(val_hi) - uint64_t(val) > 256) val_hi = val + 256;
                    }
                    cur.match(TK_COLON);
                    if (switch_depth > 0) {
                        if (env->compile_flags & CF_AARCH64) {
                            auto& frame=sc->switches[switch_depth-1];
                            const auto& t=env->types[frame.expr_tid];
                            // Compare in the promoted type of the selector.
                            if (t.size==4) {
                                val=t.is_unsigned ? int64_t(uint32_t(val)) : int64_t(int32_t(val));
                                val_hi=t.is_unsigned ? int64_t(uint32_t(val_hi)) : int64_t(int32_t(val_hi));
                            }
                            if (t.is_unsigned ? uint64_t(val)>uint64_t(val_hi) : val>val_hi) continue;
                            uint8_t range=val!=val_hi;
                            if (FC_MAX_CASES-num_cases < 1u+range) {
                                err_code=-115;
                                continue;
                            }
                            sc->cases[num_cases++]={val,a.pos,range};
                            if (range) sc->cases[num_cases++]={val_hi,a.pos,0};
                            frame.case_count+=1u+range;
                            continue;
                        }
                        for (int64_t cv = val; cv <= val_hi && num_cases < FC_MAX_CASES; cv++) {
                            sc->cases[num_cases++] = {cv, a.pos, 0};
                            sc->switches[switch_depth - 1].case_count++;
                            if (cv == val_hi) break; // Avoid signed overflow for case INT64_MAX.
                        }
                    }
                    continue;
                }
                if (lk == TK_DEFAULT) {
                    cur.pos++;
                    cur.match(TK_COLON);
                    if (switch_depth > 0) {
                        sc->switches[switch_depth - 1].default_pos = (int32_t)a.pos;
                    }
                    continue;
                }
                break;
            }
            if (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
                if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                else gen_stmt(depth + 1);
            }
            return;
        }

        // `if (cond) stmt [else if (cond) stmt]* [else stmt]`
        // Includes compile-time constant dead-branch elimination (prevents undefined __compiletime_assert_* refs!)
        if (k == TK_IF) {
#ifdef GPUCC_ARCH_D_ONLY
            if (par_desc && par_desc->mode == PAR_IFCHAIN && !par_desc->skel_ok &&
                !inline_depth && cur.pos == par_desc->seq_start_tok) {
                if (!has_any_cleanup && num_locals < FC_MAX_LOCALS && switch_depth == 0) {
                    invalidate_mutated_locals(par_desc->seq_start_tok, par_desc->seq_end_tok);
                    snapshot_par_state(*par_desc);
                    par_desc->hole_ir_pos = a.pos;
                    par_desc->sw_j_disp = UINT32_MAX;
                    bool has_ol = (loop_depth > 0);
                    par_desc->has_outer_loop = has_ol ? 1u : 0u;
                    uint32_t d_brk = a.jmp_rel32();
                    if (has_ol && num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = d_brk;
                    uint32_t d_cnt = a.jmp_rel32();
                    if (has_ol && num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = d_cnt;
                    uint32_t d_ret = a.jmp_rel32();
                    if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = d_ret;
                    par_desc->suffix_skel_pos = a.pos;
                    par_desc->skel_brk_pos = a.pos;
                    par_desc->skel_ok = 1;
                    cur.pos = par_desc->seq_end_tok;
                    stmt_terminated = false;
                    return;
                }
            }
            bool is_par_if = par_in_chunk && par_ifchain_top;
            if (is_par_if) par_ifchain_top = false;
#endif
            uint32_t jmp_base = sc->if_jmp_sp;
            bool all_terminated = (env->compile_flags & CF_AARCH64) != 0;
            int n_end_jmps = 0;
            while (cur.pos < cur.end) {
                cur.pos++; // consume 'if'
                if (cur.kind() == TK_LPAREN) {
                    uint32_t cond_s = cur.pos + 1;
                    uint32_t save_lp = cur.pos;
                    uint32_t m_rp = cur.ts->d_match ? __ldg(cur.ts->d_match + save_lp) : UINT32_MAX;
                    if (m_rp != UINT32_MAX && m_rp < cur.end) cur.pos = m_rp + 1u;
                    else cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    uint32_t cond_e = (cur.pos > cond_s) ? (cur.pos - 1) : cond_s;
                    int64_t cval = 0;
                    bool cond_has_se = false;
                    if (if_cond_maybe_const(cond_s, cond_e) && is_range_const_bool(cond_s, cond_e, cval, 0, &cond_has_se)) {
                        // Do NOT dead-branch-skip if the skipped branch contains a C label (`goto _label;` in Linux `scoped_guard`)!
                        bool dead_has_label = false;
                        {
                            uint32_t save_after = cur.pos;
                            if (cval == 0) {
                                uint32_t ds = cur.pos;
                                skip_dead_stmt(0);
                                dead_has_label = range_has_label(ds, cur.pos);
                            } else {
                                skip_dead_stmt(0);
                                if (cur.match(TK_ELSE)) {
                                    uint32_t ds = cur.pos;
                                    skip_dead_stmt(0);
                                    dead_has_label = range_has_label(ds, cur.pos);
                                }
                            }
                            cur.pos = save_after;
                        }
                        if (!dead_has_label) {
                            if (cond_has_se) {
                                uint32_t after_cond = cur.pos;
                                cur.pos = save_lp;
                                cur.match(TK_LPAREN);
                                gen_expr(depth + 1);
                                cur.match(TK_RPAREN);
                                cur.pos = after_cond;
                            }
                            if (cval != 0) {
                                gen_stmt(depth + 1);
                                if (cur.match(TK_ELSE)) skip_dead_stmt(0);
#ifdef GPUCC_ARCH_D_ONLY
                                if (is_par_if && par_ifchain_has_more) {
                                    uint32_t j_end = a.jmp_rel32();
                                    if (par_chunk_res->num_exits < 128u) par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                                    else par_chunk_abort = true;
                                }
#endif
                            } else {
                                skip_dead_stmt(0);
                                if (cur.match(TK_ELSE)) {
                                    if (cur.kind() == TK_IF) continue;
                                    gen_stmt(depth + 1);
                                } else {
                                    stmt_terminated = false;
                                }
                            }
                            // Earlier runtime branches may still reach the
                            // statement following a folded else-if.
                            if (env->compile_flags & CF_AARCH64) stmt_terminated &= all_terminated;
                            break;
                        }
                    }
                    cur.pos = save_lp;
                }
                cur.match(TK_LPAREN);
                uint32_t j_else = 0u;
                bool fast_if = false;
                {
                    uint8_t ik0 = cur.kind();
                    // Fast-path: `if (local)` / `if (!local)` / `if (local == 0)` / `if (local != 0)` for scalar int/ptr stack locals!
                    uint32_t loc_p = UINT32_MAX, end_p = UINT32_MAX;
                    bool neg_cond = false;
                    if (ik0 == TK_IDENT) {
                        uint8_t ik1 = cur.kind(1);
                        if (ik1 == TK_RPAREN) {
                            loc_p = cur.pos; end_p = cur.pos + 2u; neg_cond = false;
                        } else if ((ik1 == TK_EQ || ik1 == TK_NE) && cur.kind(2) == TK_INT &&
                                   cur.tok_val(2) == 0ULL && cur.kind(3) == TK_RPAREN) {
                            loc_p = cur.pos; end_p = cur.pos + 4u; neg_cond = (ik1 == TK_EQ);
                        }
                    } else if (ik0 == TK_BANG && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_RPAREN) {
                        loc_p = cur.pos + 1u; end_p = cur.pos + 3u; neg_cond = true;
                    }
                    if (loc_p != UINT32_MAX) {
                        int32_t li = find_local(__ldg(cur.vals + loc_p), nullptr, __ldg(cur.lens + loc_p));
                        if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind != 3 && sc->locals[li].known_kind != 4) {
                            uint32_t ltid = sc->locals[li].type_id;
                            uint8_t ltk = env->types[ltid].kind;
                            if ((ltk >= TY_BOOL && ltk <= TY_U64) || ltk == TY_PTR || ltk == TY_ENUM) {
                                emit_load(ltid, RBP, sc->locals[li].rbp_off);
                                a.test_rr64(RAX, RAX);
                                j_else = a.jcc_rel32(neg_cond ? CC_NE : CC_E);
                                cur.pos = end_p;
                                fast_if = true;
                            }
                        }
                    }
                }
                if (!fast_if) {
                    ExprVal cv = gen_expr(depth + 1);
                    cur.match(TK_RPAREN);
                    j_else = emit_branch_cond(ty_decay(*env, cv.type_id), true);
                }
                branch_depth++;
                gen_stmt(depth + 1);
                if (cur.match(TK_ELSE)) {
                    all_terminated &= stmt_terminated;
                    uint32_t j_end = a.jmp_rel32();
#ifdef GPUCC_ARCH_D_ONLY
                    if (is_par_if && par_ifchain_has_more) {
                        if (par_chunk_res->num_exits < 128u) par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                        else par_chunk_abort = true;
                    } else
#endif
                    if (sc->if_jmp_sp < 512) {
                        sc->if_end_jmps[sc->if_jmp_sp++] = j_end;
                        n_end_jmps++;
                    }
                    a.patch_branch(j_else, a.pos);
                    if (cur.kind() == TK_IF && (sc->if_jmp_sp < 511
#ifdef GPUCC_ARCH_D_ONLY
                        || (is_par_if && par_ifchain_has_more)
#endif
                    )) {
                        branch_depth--;
                        continue; // iterate instead of recursing!
                    }
                    gen_stmt(depth + 1);
                    branch_depth--;
                    stmt_terminated &= all_terminated;
                    break;
                } else {
#ifdef GPUCC_ARCH_D_ONLY
                    if (is_par_if && par_ifchain_has_more) {
                        uint32_t j_end = a.jmp_rel32();
                        if (par_chunk_res->num_exits < 128u) par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                        else par_chunk_abort = true;
                    }
#endif
                    branch_depth--;
                    a.patch_branch(j_else, a.pos);
                    stmt_terminated = false;
                    break;
                }
            }
            for (int i = 0; i < n_end_jmps; i++) a.patch_branch(sc->if_end_jmps[jmp_base + (uint32_t)i], a.pos);
            sc->if_jmp_sp = jmp_base;
            return;
        }

        // `while (cond) stmt`
        if (k == TK_WHILE) {
            invalidate_mutated_locals(cur.pos, cur.end);
            cur.pos++; cur.match(TK_LPAREN);
            uint32_t loop_top = a.pos;
            uint32_t j_exit = UINT32_MAX;
            if (!take_true_loop_condition(TK_RPAREN)) {
                ExprVal cv = gen_expr(depth + 1);
                j_exit = emit_branch_cond(ty_decay(*env, cv.type_id), true);
            }
            cur.match(TK_RPAREN);

            uint32_t b_start = num_breaks, c_start = num_conts;
            if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, c_start, false, num_locals};
            else if (env->compile_flags & CF_AARCH64) { err_code=-115; cur.pos=cur.end; return; }
            branch_depth++;
            gen_stmt(depth + 1);
            branch_depth--;
            if (loop_depth > 0) loop_depth--;

            uint32_t j_back = a.jmp_rel32();
            a.patch_branch(j_back, loop_top);
            uint32_t exit_pos = a.pos;
            if (j_exit != UINT32_MAX) a.patch_branch(j_exit, exit_pos);
            for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], loop_top);
            for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
            num_conts = c_start; num_breaks = b_start;
            stmt_terminated = false;
            return;
        }

        // `do stmt while (cond);`
        if (k == TK_DO) {
            invalidate_mutated_locals(cur.pos, cur.end);
            cur.pos++;
            uint32_t loop_top = a.pos;
            uint32_t b_start = num_breaks, c_start = num_conts;
            if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, c_start, false, num_locals};
            else if (env->compile_flags & CF_AARCH64) { err_code=-115; cur.pos=cur.end; return; }
            branch_depth++;
            gen_stmt(depth + 1);
            branch_depth--;
            if (loop_depth > 0) loop_depth--;
            // The body executes at least once. Either a break or a
            // continue can still reach the successor of a do-while.
            bool terminal = (env->compile_flags & CF_AARCH64) && stmt_terminated &&
                            num_breaks==b_start && num_conts==c_start;

            uint32_t cont_pos = a.pos;
            for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], cont_pos);
            num_conts = c_start;

            cur.match(TK_WHILE); cur.match(TK_LPAREN);
            uint32_t j_back;
            if (take_true_loop_condition(TK_RPAREN)) j_back = a.jmp_rel32();
            else {
                ExprVal cv = gen_expr(depth + 1);
                j_back = emit_branch_cond(ty_decay(*env, cv.type_id), false);
            }
            cur.match(TK_RPAREN); cur.match(TK_SEMI);
            a.patch_branch(j_back, loop_top);

            uint32_t exit_pos = a.pos;
            for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
            num_breaks = b_start;
            stmt_terminated = terminal;
            return;
        }

        // `for (init; cond; inc) stmt` (including C99 `for (int i = 0; ...)`)
        if (k == TK_FOR) {
            invalidate_mutated_locals(cur.pos, cur.end);
            cur.pos++; cur.match(TK_LPAREN);
            push_scope();
            if (cur.kind() != TK_SEMI) {
                if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                else { gen_expr(depth + 1); cur.match(TK_SEMI); }
            } else cur.pos++;
            invalidate_mutated_locals(cur.pos, cur.end);

            uint32_t cond_pos = a.pos;
            uint32_t j_exit = UINT32_MAX;
            if (cur.kind() != TK_SEMI && !take_true_loop_condition(TK_SEMI)) {
                ExprVal cv = gen_expr(depth + 1);
                j_exit = emit_branch_cond(ty_decay(*env, cv.type_id), true);
            }
            cur.match(TK_SEMI);

            // Jump over inc to body, emit inc after body!
            uint32_t inc_tok_start = cur.pos;
            // Skip inc tokens cleanly until matching ')'
            int pd = 0;
            while (cur.pos < cur.end) {
                uint8_t tk = cur.kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                cur.pos++;
            }
            uint32_t inc_tok_end = cur.pos;
            cur.match(TK_RPAREN);

            uint32_t b_start = num_breaks, c_start = num_conts;
            if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, c_start, false, num_locals};
            else if (env->compile_flags & CF_AARCH64) { err_code=-115; cur.pos=cur.end; return; }
            branch_depth++;
            gen_stmt(depth + 1);
            if (loop_depth > 0) loop_depth--;

            uint32_t cont_pos = a.pos;
            for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], cont_pos);
            num_conts = c_start;

            if (inc_tok_start < inc_tok_end) {
                TokCursor saved = cur;
                cur.pos = inc_tok_start;
                cur.end = inc_tok_end;
                gen_expr(depth + 1);
                cur = saved;
            }
            branch_depth--;
            uint32_t j_back = a.jmp_rel32();
            a.patch_branch(j_back, cond_pos);

            uint32_t exit_pos = a.pos;
            if (j_exit != UINT32_MAX) a.patch_branch(j_exit, exit_pos);
            for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
            num_breaks = b_start;
            stmt_terminated = false;
            pop_scope(true);
            return;
        }

        // `switch (expr) stmt` (outlined!)
        if (k == TK_SWITCH) {
            gen_stmt_switch(depth);
            return;
        }

        if (k == TK_BREAK) {
            cur.pos++; cur.match(TK_SEMI);
            if (loop_depth > 0 && has_cleanup_in(sc->loops[loop_depth - 1].local_base)) {
                emit_cleanups_down_to(sc->loops[loop_depth - 1].local_base);
            }
            if (num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = a.jmp_rel32();
            else if (env->compile_flags & CF_AARCH64) err_code = -115;
            stmt_terminated = true;
            return;
        }
        if (k == TK_CONTINUE) {
            cur.pos++; cur.match(TK_SEMI);
            for (int32_t li = (int32_t)loop_depth - 1; li >= 0; li--) {
                if (!sc->loops[li].is_switch) {
                    if (has_cleanup_in(sc->loops[li].local_base)) emit_cleanups_down_to(sc->loops[li].local_base);
                    break;
                }
            }
            if (num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = a.jmp_rel32();
            else if (env->compile_flags & CF_AARCH64) err_code = -115;
            stmt_terminated = true;
            return;
        }
        if (k == TK_GOTO) {
            cur.pos++;
            if (cur.kind() == TK_IDENT) {
                uint32_t jp = a.jmp_rel32();
                if (num_gotos < FC_MAX_GOTOS) sc->gotos[num_gotos++] = {cur.tok_val(), tag_cur_off(cur.tok_off()), cur.tok_len(), jp, cur_inline_id};
                else if (env->compile_flags & CF_AARCH64) err_code = -115;
                cur.pos++;
            }
            cur.match(TK_SEMI);
            stmt_terminated = true;
            return;
        }
        if (k == TK_RETURN) {
            cur.pos++;
            bool has_rv = (cur.kind() != TK_SEMI);
            if (!has_rv && (env->compile_flags & CF_ERR_RETURN) && env->types[ret_tid].kind!=TY_VOID)
                err_code = -108;
            if (has_rv) {
                bool fast_ret = false;
                if (!ty_is_agg(env->types[ret_tid])) {
                    uint32_t r_next = 0, r_tid = 0; int64_t r_iv = 0; int32_t r_slot = 0;
                    if (try_peek_imm_leaf(r_next, r_iv, r_tid) &&
                        r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI) {
                        a.mov_ri64(RAX, (uint64_t)r_iv);
                        implicit_cast(r_tid, ret_tid);
                        cur.pos = r_next;
                        fast_ret = true;
                    } else if (try_peek_local_scalar_leaf(r_next, r_slot, r_tid) &&
                               r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI) {
                        emit_load(r_tid, RBP, r_slot);
                        implicit_cast(r_tid, ret_tid);
                        cur.pos = r_next;
                        fast_ret = true;
                    } else if ((env->compile_flags & CF_NO_SSE) && ty_is_int(env->types[ret_tid])) {
                        uint32_t ce = scan_expr_end(cur.pos, false);
                        if (ce > cur.pos && try_emit_const_fp_as_int(cur.pos, ce, ret_tid)) {
                            cur.pos = ce;
                            fast_ret = true;
                        }
                    }
                }
                if (fast_ret && (env->compile_flags & CF_ERR_RETURN) && env->types[ret_tid].kind==TY_VOID)
                    err_code = -108;
                if (!fast_ret) {
                    ExprVal rv = gen_expr(depth + 1);
                    uint32_t rvt = ty_decay(*env, rv.type_id);
                    if ((env->compile_flags & CF_ERR_RETURN) &&
                        (env->types[ret_tid].kind==TY_VOID) != (env->types[rvt].kind==TY_VOID))
                        err_code = -108;
                    if (a64_wide_int(*env,env->types[ret_tid])) {
                        implicit_cast(rvt,ret_tid);
                        rvt=ret_tid;
                    }
                    if (ty_is_agg(env->types[ret_tid]) && env->types[ret_tid].size > 0) {
                        if (!ty_is_agg(env->types[rvt])) {
                            // Already scalar value in RAX (e.g. cast/bit-pattern return of <=8B struct) — do NOT deref!
#ifdef GPUCC_ARCH_D_ONLY
                        } else if (unsigned nq = a64_simd_count(*env, env->types[ret_tid])) {
                            a.mov_rr64(R10, RAX);
                            a.a64_simd_mem(false, 0, nq, env->types[ret_tid].size);
#endif
                        } else if (sret_rbp_off != 0) {
                            // Copy struct at [RAX] to hidden sret ptr at [rbp + sret_rbp_off] and return sret ptr in RAX!
                            a.mov_rm64(RDI, RBP, sret_rbp_off);
                            a.mov_rr64(RSI, RAX);
                            a.mov_ri64(RCX, env->types[ret_tid].size);
                            a.rep_movsb();
                            a.mov_rm64(RAX, RBP, sret_rbp_off);
                        } else {
                            SysvClass rc = classify_sysv_agg(*env, ret_tid);
                            a.mov_rr64(R10, RAX);
                            int gp_r = 0, fp_r = 0;
                            if (rc.lo == SYSV_INT) { return_word(gp_r == 0 ? RAX : second_result_reg(), 0, env->types[ret_tid].size); gp_r++; }
                            else if (rc.lo == SYSV_SSE) { a.movsd_xm((uint8_t)fp_r++, R10, 0); }
                            if (rc.n_eightbytes == 2) {
                                if (rc.hi == SYSV_INT) { return_word(gp_r == 0 ? RAX : second_result_reg(), 8, env->types[ret_tid].size - 8); gp_r++; }
                                else if (rc.hi == SYSV_SSE) { a.movsd_xm((uint8_t)fp_r++, R10, 8); }
                            }
                        }
                    } else {
                        implicit_cast(rvt, ret_tid);
                    }
                }
            }
            cur.match(TK_SEMI);
            if (has_cleanup_in(fn_local_base)) {
                if (has_rv && env->types[ret_tid].kind != TY_VOID) {
                    bool rf = ty_is_float(env->types[ret_tid]);
                    int32_t s1 = alloc_stack(8, 8);
                    int32_t s2 = alloc_stack(8, 8);
                    if (rf) { a.movsd_mx(RBP, s1, XMM0); a.movsd_mx(RBP, s2, XMM1); }
                    else { a.mov_mr64(RBP, s1, RAX); a.mov_mr64(RBP, s2, second_result_reg()); }
                    emit_cleanups_down_to(fn_local_base);
                    if (rf) { a.movsd_xm(XMM0, RBP, s1); a.movsd_xm(XMM1, RBP, s2); }
                    else { a.mov_rm64(RAX, RBP, s1); a.mov_rm64(second_result_reg(), RBP, s2); }
                } else {
                    emit_cleanups_down_to(fn_local_base);
                }
            }
            if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = a.jmp_rel32();
            else if (env->compile_flags & CF_AARCH64) err_code = -115;
            stmt_terminated = true;
            return;
        }

        // Fast-path: `local++;` / `local--;` / `++local;` / `--local;` for 32/64-bit integer stack locals!
        if ((k == TK_IDENT && (cur.kind(1) == TK_INC || cur.kind(1) == TK_DEC) && cur.kind(2) == TK_SEMI) ||
            ((k == TK_INC || k == TK_DEC) && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_SEMI)) {
            uint32_t idp = (k == TK_IDENT) ? cur.pos : (cur.pos + 1u);
            uint8_t  opk = (k == TK_IDENT) ? cur.kind(1) : k;
            int32_t li = find_local(__ldg(cur.vals + idp), nullptr, __ldg(cur.lens + idp));
            if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind != 3 && sc->locals[li].known_kind != 4) {
                uint32_t ltid = sc->locals[li].type_id;
                uint8_t ltk = env->types[ltid].kind;
                if (!env->types[ltid].is_atomic && (ltk == TY_I32 || ltk == TY_U32 || ltk == TY_I64 || ltk == TY_U64)) {
                    if (sc->locals[li].known_kind == 1) const_memo_epoch++;
                    sc->locals[li].known_kind = 0;
                    int32_t slot = sc->locals[li].rbp_off;
                    emit_load(ltid, RBP, slot);
                    if (opk == TK_INC) a.add_ri64(RAX, 1); else a.sub_ri64(RAX, 1);
                    emit_store(ltid, RBP, slot);
                    cur.pos += 3u;
                    stmt_terminated = false;
                    return;
                }
            }
        }

        // Require a standalone direct call. A call nested in a conditional
        // expression need not execute on every path through the statement.
        bool terminal = false;
#ifdef GPUCC_ARCH_D_ONLY
        if ((env->compile_flags & CF_AARCH64) &&
            (k==TK_IDENT || k==TK_BUILTIN_TRAP || k==TK_BUILTIN_UNREACHABLE) &&
            cur.kind(1)==TK_LPAREN && cur.ts->d_match) {
            uint32_t end=cur.ts->d_match[cur.pos+1];
            if (end<cur.end && end+1<cur.end && cur.kinds[end+1]==TK_SEMI) {
                if (k!=TK_IDENT) terminal=true;
                else if (find_local(cur.tok_val(),cur.tok_str(),cur.tok_len())<0) {
                    int sid=tu_find_sym(*env,cur.src,env->sym_hash,cur.tok_val(),cur.tok_str(),cur.tok_len());
                    terminal=sid>=0 && env->syms[sid].kind==SYM_FUNC && env->syms[sid].no_return;
                }
            }
        }
#endif
        gen_expr(depth + 1);
        cur.match(TK_SEMI);
        stmt_terminated = terminal;
    }

    // ---- Top-Level Function Compilation Entry ----
    __device__ __noinline__ void compile_function() {
        const TypeRec& ft = env->types[func_type_id];
        ret_tid = ft.base;
        frame_used = 0;
        max_frame_used = 0;
        num_locals = num_ltypedefs = scope_depth = num_breaks = num_conts = num_cases = 0;
        switch_depth = loop_depth = num_labels = num_gotos = num_rets = 0;
        sret_rbp_off = rsa_rbp_off = 0;
        va_gp_start = va_fp_start = 0;
        va_overflow_off = 16;
        static_seq = 0;
        asm_seq = 0;
        inline_depth = 0;
        inline_seq = 0;
        cur_inline_id = 0;
        fn_local_base = 0;
        branch_depth = 0;
        has_any_const_local = false;
        has_any_cleanup = false;
        num_const_locals = 0;
        const_local_bloom = 0ULL;
        const_local_gen = 1;
        last_inval_gen = 0;
        last_inval_end = 0;
        err_code = 0;
        sizeof_divisor_pos = UINT32_MAX;
        if (!local_hash_ptr)  local_hash_ptr = sc->local_hash;
        if (!sym_cache_ptr)   { sym_cache_ptr = sc->sym_cache; sym_cache_mask = 63u; }
        if (!field_cache_ptr) { field_cache_ptr = sc->field_cache; field_cache_mask = 63u; }
#ifdef GPUCC_ARCH_D_ONLY
        // Epoch-based O(1) cache invalidation (eliminates 640 strided global stores = 10.7KB per function!)
        const_memo_epoch = ++sc->memo_epoch;
        if (const_memo_epoch == 0u) {
            for (int m = 0; m < 256; m++) sc->const_memo[m].epoch = 0;
            const_memo_epoch = sc->memo_epoch = 1u;
        }
        cache_epoch = ++sc->cache_epoch;
        if (cache_epoch == 0u) {
            for (uint32_t c = 0; c <= field_cache_mask; c++) field_cache_ptr[c].pad = 0;
            for (uint32_t c = 0; c <= sym_cache_mask; c++) sym_cache_ptr[c].epoch = 0;
            cache_epoch = sc->cache_epoch = 1u;
        }
#else
        const_memo_epoch = 1;
        cache_epoch = 1;
        for (int b = 0; b < 256; b++) local_hash_ptr[b] = -1;
        for (int m = 0; m < 256; m++) sc->const_memo[m].epoch = 0;
        for (uint32_t c = 0; c <= field_cache_mask; c++) field_cache_ptr[c].pad = 0;
        for (uint32_t c = 0; c <= sym_cache_mask; c++) sym_cache_ptr[c].epoch = 0;
#endif

        // Prologue: push rbp; mov rbp, rsp; sub rsp, <imm32 patched at end>
        a.push(RBP);
        a.mov_rr64(RBP, RSP);
        a.rex(true, 0, 0, RSP); a.emit8(0x81); a.modrm(3, 5, RSP); // sub rsp, imm32
        uint32_t frame_imm_at = a.pos;
        a.emit32(0);

        needs_guard = false;
#ifdef GPUCC_ARCH_D_ONLY
        const bool protect = (env->compile_flags & CF_STACK_STRONG) &&
                             !env->syms[func_sym_id].no_stack_protector;
        uint32_t guard_at = a.pos;
        if (protect) {
            alloc_stack(8,8); // reserve fp-8 before parameter spills or local storage
            a.nop();          // patched only for functions requiring a guard
        }
#endif

        // Save the entire SIMD register for vector varargs and HVAs.
        if (ft.is_variadic && (env->compile_flags & CF_AARCH64)) {
            static const uint8_t regs[] = {RDI, RSI, RDX, RCX, R8, R9, 16, 17};
            bool fp = !(env->compile_flags & CF_NO_SSE);
            rsa_rbp_off = alloc_stack(fp ? 192 : 64, 16);
            for (int i=0; i<8; ++i) a.mov_mr64(RBP, rsa_rbp_off + i*8, regs[i]);
#ifdef GPUCC_ARCH_D_ONLY
            if (fp) {
                a.lea(R10, RBP, rsa_rbp_off + 64, 128);
                a.a64_vector_mem(true, 0, 8);
            }
#endif
        } else if (ft.is_variadic) {
            rsa_rbp_off = alloc_stack(176, 16);
            a.mov_mr64(RBP, rsa_rbp_off + 0,  RDI);
            a.mov_mr64(RBP, rsa_rbp_off + 8,  RSI);
            a.mov_mr64(RBP, rsa_rbp_off + 16, RDX);
            a.mov_mr64(RBP, rsa_rbp_off + 24, RCX);
            a.mov_mr64(RBP, rsa_rbp_off + 32, R8);
            a.mov_mr64(RBP, rsa_rbp_off + 40, R9);
            if (!(env->compile_flags & CF_NO_SSE)) {
                for (int x = 0; x < 8; x++) a.movsd_mx(RBP, rsa_rbp_off + 48 + x * 16, (uint8_t)x);
            }
        }

        // Virtual registers 16 and 17 carry AAPCS64 arguments x6 and x7.
        static const uint8_t GP_REGS[8] = {RDI, RSI, RDX, RCX, R8, R9, 16, 17};
        const int gp_limit = (env->compile_flags & CF_AARCH64) ? 8 : 6;
        int gp_idx = 0, fp_idx = 0;
        int32_t caller_stk_off = 16; // first stack arg is at [rbp + 16]

        // Hidden sret pointer in RDI if returning >16B struct
        if (ty_is_agg(env->types[ret_tid]) && env->types[ret_tid].size > 0 &&
            classify_sysv_agg(*env, ret_tid).n_eightbytes == 0 && !a64_simd_count(*env, env->types[ret_tid])) {
            sret_rbp_off = alloc_stack(8, 8);
            a.mov_mr64(RBP, sret_rbp_off, (env->compile_flags & CF_AARCH64) ? RAX : GP_REGS[gp_idx++]);
        }

        // Bind named function parameters to local stack slots!
        for (uint32_t i = 0; i < ft.members_count; i++) {
            const FuncParamRec& pr = env->params[ft.members_start + i];
            const TypeRec& pt = env->types[pr.type_id];
            // Some incoming parameters are spilled with a full register store.
            bool wide_spill = (env->compile_flags & CF_AARCH64) && pt.size < 8;
            int32_t slot = wide_spill ? alloc_stack(8, 8) :
                           alloc_stack(pt.size ? pt.size : 8, pt.align ? pt.align : 8);

#ifdef GPUCC_ARCH_D_ONLY
            if (a64_empty_record(*env,pt)) {
                // Keep an addressable local below, without consuming an
                // argument register or advancing the incoming stack cursor.
            } else if (int nq = a64_simd_count(*env, pt)) {
                if (fp_idx + nq <= 8) {
                    a.lea(R10, RBP, slot, pt.size);
                    a.a64_simd_mem(true, fp_idx, nq, pt.size);
                    fp_idx += nq;
                } else {
                    fp_idx = 8;
                    if (pt.size==16*nq) caller_stk_off = (caller_stk_off + 15) & ~15;
                    a.lea(R10, RBP, caller_stk_off, pt.size);
                    a.a64_simd_mem(false, 16, nq, pt.size);
                    a.lea(R10, RBP, slot, pt.size);
                    a.a64_simd_mem(true, 16, nq, pt.size);
                    caller_stk_off += (pt.size+7)&~7u;
                }
            } else if ((env->compile_flags & CF_AARCH64) && a64_indirect_struct(*env, pt)) {
                if (gp_idx < gp_limit) a.mov_rr64(R10, GP_REGS[gp_idx++]);
                else {
                    a.mov_rm64(R10, RBP, caller_stk_off);
                    caller_stk_off += 8;
                }
                a.lea(R11, RBP, slot, pt.size);
                a.a64_copy_param(pt.size);
            } else
#endif
            if (ty_is_agg(pt)) {
                if (a64_wide_int(*env,pt)) {
                    gp_idx=(gp_idx+1)&~1;
                    if (gp_idx==gp_limit) caller_stk_off=(caller_stk_off+15)&~15;
                }
                SysvClass pc = classify_sysv_agg(*env, pr.type_id);
                int need_gp = (pc.lo == SYSV_INT ? 1 : 0) + (pc.n_eightbytes == 2 && pc.hi == SYSV_INT ? 1 : 0);
                int need_fp = (pc.lo == SYSV_SSE ? 1 : 0) + (pc.n_eightbytes == 2 && pc.hi == SYSV_SSE ? 1 : 0);
                if (pc.n_eightbytes > 0 && gp_idx + need_gp <= gp_limit && fp_idx + need_fp <= 8) {
                    if (pc.lo == SYSV_INT) a.mov_mr64(RBP, slot, GP_REGS[gp_idx++]);
                    else if (pc.lo == SYSV_SSE) a.movsd_mx(RBP, slot, (uint8_t)fp_idx++);
                    if (pc.n_eightbytes == 2) {
                        if (pc.hi == SYSV_INT) a.mov_mr64(RBP, slot + 8, GP_REGS[gp_idx++]);
                        else if (pc.hi == SYSV_SSE) a.movsd_mx(RBP, slot + 8, (uint8_t)fp_idx++);
                    }
                } else {
                    if (env->compile_flags & CF_AARCH64) gp_idx = gp_limit;
                    int nq = (int)((pt.size + 7) / 8);
                    for (int q = 0; q < nq; q++) {
                        a.mov_rm64(R10, RBP, caller_stk_off + q * 8);
                        a.mov_mr64(RBP, slot + q * 8, R10);
                    }
                    caller_stk_off += nq * 8;
                }
            } else if (ty_is_float(pt)) {
                if (fp_idx < 8) {
                    if (pt.kind == TY_F32) a.movss_mx(RBP, slot, (uint8_t)fp_idx++);
#ifdef GPUCC_ARCH_D_ONLY
                    else if (ty_is_half(pt)) a.store_h(RBP,slot,(uint8_t)fp_idx++);
#endif
                    else a.movsd_mx(RBP, slot, (uint8_t)fp_idx++);
                } else {
                    a.mov_rm64(R10, RBP, caller_stk_off);
                    a.mov_mr64(RBP, slot, R10);
                    caller_stk_off += 8;
                }
            } else {
                bool is32 = (pt.kind == TY_I32 || pt.kind == TY_U32 || pt.kind == TY_ENUM);
                if (gp_idx < gp_limit) {
                    if (is32) a.mov_mr32(RBP, slot, GP_REGS[gp_idx++]);
                    else a.mov_mr64(RBP, slot, GP_REGS[gp_idx++]);
                } else {
                    a.mov_rm64(R10, RBP, caller_stk_off);
                    if (is32) a.mov_mr32(RBP, slot, R10);
                    else a.mov_mr64(RBP, slot, R10);
                    caller_stk_off += 8;
                }
            }

            if (pr.name_len > 0) {
                if ((env->warnings.enabled & AW_NONNULL) && pt.kind==TY_PTR && cur.kind()==TK_LBRACE)
                    check_nonnull(pr.name_hash,i+1);
                if ((env->warnings.enabled & (AW_UNUSED_PARAM | AW_SET_PARAM)) && cur.kind()==TK_LBRACE) {
                    bool annotated=false;
                    for (unsigned j=cur.pos; j && cur.kinds[j-1]!=TK_SEMI && cur.kinds[j-1]!=TK_RBRACE; --j) {
                        if (cur.kinds[j-1]==TK_ATTRIBUTE) { annotated=true; break; }
                    }
                    if (!annotated) check_local_use(pr.name_hash,cur.pos+1,true);
                }
                add_local(pr.name_hash, pr.name_off, pr.name_len, pr.type_id, slot, 0);
            }
        }

        va_gp_start = (uint32_t)(gp_idx * 8);
        va_fp_start = (uint32_t)(((env->compile_flags & CF_AARCH64) ? 0 : 48) + fp_idx * 16);
        va_overflow_off = caller_stk_off;

        // Parse and compile function body `{ ... }`!
        gen_stmt(0);

        // Patch all goto statements to their target labels (scoped by inline_id so multiple inlined helpers don't collide!)
        for (uint32_t g = 0; g < num_gotos; g++) {
            const GotoPatch& gp = sc->gotos[g];
            for (uint32_t l = 0; l < num_labels; l++) {
                const LabelRec& lr = sc->labels[l];
                if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                    dev_streq(tu_str_ptr(*env, cur.ts->d_src, lr.off), lr.len, tu_str_ptr(*env, cur.ts->d_src, gp.off), gp.len)) {
                    a.patch_branch(gp.jmp_disp_at, lr.code_pos);
                    break;
                }
            }
        }

#ifdef GPUCC_ARCH_D_ONLY
        if ((env->compile_flags & CF_AARCH64) && !stmt_terminated && env->types[ret_tid].kind!=TY_VOID) {
            const SymRec& fn = env->syms[func_sym_id];
            if (!(env->compile_flags & CF_FREESTANDING) && fn.name_hash==decl_fnv1a_cstr("main") && fn.linkage!=LINK_STATIC)
                a.mov_ri32(RAX,0);
            else if (env->compile_flags & CF_ERR_RETURN)
                a.a64_fallthrough();
        }
#endif
        // Epilogue (all return statements jump here!)
        uint32_t epi_pos = a.pos;
        for (uint32_t r = 0; r < num_rets; r++) a.patch_branch(sc->ret_patches[r], epi_pos);
#ifdef GPUCC_ARCH_D_ONLY
        if (protect && needs_guard) {
            int32_t fail = find_or_add_extern_func("__stack_chk_fail", 16, TID_VOID);
            bool sysreg = env->compile_flags & CF_STACK_SYSREG;
            int32_t guard = sysreg ? 0 : stack_guard_symbol();
            if (fail < 0 || guard < 0) err_code = -99;
            else {
                uint32_t source = sysreg ? (env->compile_flags >> 16) & 0x7ff8u :
                                           (uint32_t)guard | 0x80000000u;
                a.stack_guard(guard_at, source, (uint32_t)fail);
            }
        } else if (protect && par_desc && par_desc->skel_ok) {
            // Reserve 1 epilogue IR_NOP slot so k_par_stitch can patch IR_A64_GUARD_CHECK
            // in-place if any parallel chunk triggers stack protection (zero fallback!).
            a.nop();
        }
#endif
        a.leave();
        a.ret();

        // Patch stack frame allocation (16-byte aligned!)
        uint32_t aligned_frame = ((uint32_t)max_frame_used + 15u) & ~15u;
        a.patch32(frame_imm_at, aligned_frame);

#ifdef GPUCC_ARCH_D_ONLY
        // Persist const_memo_epoch back to scratch (may have incremented during function!)
        sc->memo_epoch = const_memo_epoch;
        // Restore local_hash[] to all -1 in O(num_locals) (~2-4 writes instead of 256!)
        for (uint32_t i = 0; i < num_locals; i++) {
            local_hash_ptr[(uint32_t)(sc->locals[i].name_hash & 255u)] = -1;
        }
        if (par_desc && par_desc->skel_ok) {
            uint32_t hpos = par_desc->hole_ir_pos;
            if (a.overflow || err_code != 0 || num_labels > FC_MAX_LABELS || num_gotos > FC_MAX_GOTOS ||
                hpos + 3u > a.cap) {
                par_desc->skel_ok = 0;
            } else {
                uint32_t epi_from_d  = (uint32_t)a.ops[hpos + 2u].imm;
                uint32_t cont_from_d = par_desc->has_outer_loop ? (uint32_t)a.ops[hpos + 1u].imm : UINT32_MAX;
                uint32_t brk_from_d  = (par_desc->mode != PAR_SWITCH && par_desc->has_outer_loop)
                                       ? (uint32_t)a.ops[hpos + 0u].imm : par_desc->skel_brk_pos;
                if (epi_from_d == UINT32_MAX ||
                    (par_desc->has_outer_loop && cont_from_d == UINT32_MAX) ||
                    (par_desc->mode != PAR_SWITCH && par_desc->has_outer_loop && brk_from_d == UINT32_MAX)) {
                    par_desc->skel_ok = 0;
                } else {
                    par_desc->skel_ir_len     = a.pos;
                    par_desc->skel_frame_used = max_frame_used;
                    par_desc->frame_imm_at    = frame_imm_at;
                    par_desc->skel_guard_at   = guard_at;
                    par_desc->skel_epi_pos    = epi_from_d;
                    par_desc->skel_cont_pos   = cont_from_d;
                    par_desc->skel_brk_pos    = brk_from_d;
                    par_desc->skel_needs_guard = needs_guard ? 1u : 0u;
                    par_desc->skel_num_labels = num_labels;
                    for (uint32_t l = 0; l < num_labels; l++) par_desc->skel_labels[l] = sc->labels[l];
                    uint32_t ug = 0;
                    for (uint32_t g = 0; g < num_gotos; g++) {
                        uint32_t jp = sc->gotos[g].jmp_disp_at;
                        if (jp < a.cap && a.ops[jp].imm == UINT32_MAX) {
                            par_desc->skel_gotos[ug++] = sc->gotos[g];
                        }
                    }
                    par_desc->skel_num_gotos = ug;
                }
            }
        }
#endif
    }

#ifdef GPUCC_ARCH_D_ONLY
    __device__ __noinline__ void snapshot_par_state(ParFuncDesc& pd) {
        pd.ret_tid               = ret_tid;
        pd.sret_rbp_off          = sret_rbp_off;
        pd.rsa_rbp_off           = rsa_rbp_off;
        pd.va_gp_start           = va_gp_start;
        pd.va_fp_start           = va_fp_start;
        pd.va_overflow_off       = va_overflow_off;
        pd.snap_num_locals       = num_locals;
        pd.snap_num_ltypedefs    = num_ltypedefs;
        pd.snap_scope_depth      = scope_depth;
        pd.snap_num_const_locals = num_const_locals;
        pd.has_const_local       = has_any_const_local ? 1u : 0u;
        pd.snap_branch_depth     = branch_depth;
        for (uint32_t i = 0; i < num_locals; i++) pd.snap_locals[i] = sc->locals[i];
        for (uint32_t b = 0; b < 256u; b++) pd.snap_local_hash[b] = local_hash_ptr[b];
        for (uint32_t i = 0; i < num_ltypedefs; i++) pd.snap_ltypedefs[i] = sc->ltypedefs[i];
        for (uint32_t i = 0; i < scope_depth; i++) {
            pd.snap_scope_base[i]    = sc->scope_base[i];
            pd.snap_ltypedef_base[i] = sc->ltypedef_base[i];
        }
        uint32_t ncl = (num_const_locals < 64u) ? num_const_locals : 64u;
        for (uint32_t i = 0; i < ncl; i++) pd.snap_const_local_list[i] = sc->const_local_list[i];
        parse_chunk_order = pd.num_chunks + 1u;
    }

    __device__ __noinline__ void compile_par_chunk(const ParFuncDesc& pd, ParChunkResult& res) {
        ret_tid               = pd.ret_tid;
        sret_rbp_off          = pd.sret_rbp_off;
        rsa_rbp_off           = pd.rsa_rbp_off;
        va_gp_start           = pd.va_gp_start;
        va_fp_start           = pd.va_fp_start;
        va_overflow_off       = pd.va_overflow_off;
        frame_used            = pd.skel_frame_used;
        max_frame_used        = pd.skel_frame_used;
        num_locals            = pd.snap_num_locals;
        num_ltypedefs         = pd.snap_num_ltypedefs;
        scope_depth           = pd.snap_scope_depth;
        num_breaks = num_conts = num_cases = num_labels = num_gotos = num_rets = 0;
        switch_depth = loop_depth = 0;
        static_seq            = (res.chunk_idx + 1u) * 10000u;
        asm_seq               = (res.chunk_idx + 1u) * 10000u;
        inline_seq            = (res.chunk_idx + 1u) * 10000u;
        inline_depth          = 0;
        cur_inline_id         = 0;
        fn_local_base         = 0;
        branch_depth          = pd.snap_branch_depth;
        stmt_terminated       = false;
        has_any_const_local   = (pd.has_const_local != 0u);
        has_any_cleanup       = false;
        needs_guard           = false;
        num_const_locals      = pd.snap_num_const_locals;
        const_local_gen       = 1;
        last_inval_gen        = 0;
        last_inval_end        = 0;
        const_memo_epoch      = ++sc->memo_epoch;
        if (const_memo_epoch == 0u) {
            for (int m = 0; m < 256; m++) sc->const_memo[m].epoch = 0;
            const_memo_epoch = sc->memo_epoch = 1u;
        }
        if (!local_hash_ptr)  local_hash_ptr = sc->local_hash;
        if (!sym_cache_ptr)   { sym_cache_ptr = sc->sym_cache; sym_cache_mask = 63u; }
        if (!field_cache_ptr) { field_cache_ptr = sc->field_cache; field_cache_mask = 63u; }
        cache_epoch           = ++sc->cache_epoch;
        if (cache_epoch == 0u) {
            for (uint32_t c = 0; c <= field_cache_mask; c++) field_cache_ptr[c].pad = 0;
            for (uint32_t c = 0; c <= sym_cache_mask; c++) sym_cache_ptr[c].epoch = 0;
            cache_epoch = sc->cache_epoch = 1u;
        }
        err_code              = 0;
        sizeof_divisor_pos = UINT32_MAX;
        par_desc              = nullptr;
        par_chunk_res         = &res;
        par_root_scope_depth  = scope_depth;
        par_in_chunk          = true;
        par_chunk_abort       = false;
        par_ifchain_top       = (pd.mode == PAR_IFCHAIN) && (cur.kind() == TK_IF);
        par_ifchain_has_more  = (pd.mode == PAR_IFCHAIN) && (res.chunk_idx + 1u < pd.num_chunks);

        for (uint32_t i = 0; i < num_locals; i++) sc->locals[i] = pd.snap_locals[i];
        for (uint32_t b = 0; b < 256u; b++) local_hash_ptr[b] = pd.snap_local_hash[b];
        for (uint32_t i = 0; i < num_ltypedefs; i++) sc->ltypedefs[i] = pd.snap_ltypedefs[i];
        for (uint32_t i = 0; i < scope_depth; i++) {
            sc->scope_base[i]       = pd.snap_scope_base[i];
            sc->ltypedef_base[i]    = pd.snap_ltypedef_base[i];
            sc->scope_frame_base[i] = pd.skel_frame_used;
            sc->scope_label_base[i] = 0u;
        }
        const_local_bloom = 0ULL;
        uint32_t ncl = (num_const_locals < 64u) ? num_const_locals : 64u;
        for (uint32_t i = 0; i < ncl; i++) {
            uint16_t li = pd.snap_const_local_list[i];
            sc->const_local_list[i] = li;
            if (li < num_locals) const_local_bloom |= (1ULL << (sc->locals[li].name_hash & 63u));
        }

        res.num_exits   = 0;
        res.default_pos = -1;
        res.abort_flag  = 0;

        if (pd.mode == PAR_SWITCH) {
            switch_depth = 1;
            sc->switches[0] = {UINT32_MAX, 0, 0, -1, 0, pd.sw_expr_tid, pd.sw_expr_slot};
            loop_depth = 1;
            sc->loops[0] = {0, 0, true, num_locals};
        } else if (pd.has_outer_loop) {
            loop_depth = 1;
            sc->loops[0] = {0, 0, false, num_locals};
        }

        bool ended_dead = false;
        if (pd.mode == PAR_IFCHAIN) {
            gen_stmt(1);
            if (cur.pos < cur.end) par_chunk_abort = true;
            ended_dead = stmt_terminated;
        } else {
            bool block_dead = false;
            while (cur.pos < cur.end && cur.kind() != TK_EOF && !par_chunk_abort) {
                uint32_t before = cur.pos;
                if (block_dead) {
                    uint8_t dk = cur.kind();
                    if ((dk == TK_IDENT && cur.kind(1) == TK_COLON) || dk == TK_CASE || dk == TK_DEFAULT) {
                        block_dead = false;
                    } else {
                        uint32_t save_p = cur.pos;
                        skip_dead_stmt(0);
                        uint32_t probe_end = cur.pos;
                        cur.pos = save_p;
                        bool has_inner_lbl = range_has_label(save_p, probe_end);
                        if (!has_inner_lbl && switch_depth > 0) {
                            for (uint32_t p = save_p; p < probe_end; p++) {
                                if (cur.kinds[p] == TK_CASE || cur.kinds[p] == TK_DEFAULT) { has_inner_lbl = true; break; }
                            }
                        }
                        if (!has_inner_lbl) {
                            cur.pos = probe_end;
                            if (cur.pos == before) cur.pos++;
                            continue;
                        }
                        block_dead = false;
                    }
                }
                if (is_local_or_global_type_start()) {
                    par_chunk_abort = true;
                    break;
                }
                gen_stmt(1);
                if (stmt_terminated) block_dead = true;
                if (cur.pos == before) cur.pos++;
            }
            ended_dead = block_dead;
        }

        // Resolve intra-chunk gotos immediately!
        for (uint32_t g = 0; g < num_gotos; g++) {
            const GotoPatch& gp = sc->gotos[g];
            for (uint32_t l = 0; l < num_labels; l++) {
                const LabelRec& lr = sc->labels[l];
                if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                    dev_streq(tu_str_ptr(*env, cur.ts->d_src, lr.off), lr.len, tu_str_ptr(*env, cur.ts->d_src, gp.off), gp.len)) {
                    a.patch_branch(gp.jmp_disp_at, lr.code_pos);
                    break;
                }
            }
        }

        // Count unresolved gotos
        uint32_t ug = 0;
        for (uint32_t g = 0; g < num_gotos; g++) {
            uint32_t jp = sc->gotos[g].jmp_disp_at;
            if (jp < a.cap && a.ops[jp].imm == UINT32_MAX) {
                if (ug < 256u) res.gotos[ug++] = sc->gotos[g];
                else { par_chunk_abort = true; break; }
            }
        }

        uint32_t nc = (pd.mode == PAR_SWITCH) ? num_cases : 0u;
        sc->memo_epoch = const_memo_epoch;
        // Restore local_hash[] to all -1 so subsequent compile_function() calls on this worker see a clean table!
        for (uint32_t b = 0; b < 256u; b++) local_hash_ptr[b] = -1;
        if (par_chunk_abort || has_any_cleanup || a.overflow || err_code != 0 ||
            nc > 256u || num_breaks > 256u || num_conts > 128u || num_rets > 128u || num_labels > 128u) {
            res.abort_flag = 1u;
            res.ir_len     = 0;
            res.err_code   = a.overflow ? -98 : err_code;
            return;
        }

        res.ir_len      = a.pos;
        res.frame_used  = max_frame_used;
        res.default_pos = (pd.mode == PAR_SWITCH) ? sc->switches[0].default_pos : -1;
        res.num_cases   = nc;
        res.num_breaks  = num_breaks;
        res.num_conts   = num_conts;
        res.num_rets    = num_rets;
        res.num_labels  = num_labels;
        res.num_gotos   = ug;
        res.err_code    = 0;
        res.ended_dead  = (ended_dead ? 1u : 0u) | (needs_guard ? 2u : 0u);
        for (uint32_t i = 0; i < nc; i++) res.cases[i] = sc->cases[i];
        for (uint32_t i = 0; i < num_breaks; i++) res.break_patches[i] = sc->break_patches[i];
        for (uint32_t i = 0; i < num_conts; i++) res.cont_patches[i] = sc->cont_patches[i];
        for (uint32_t i = 0; i < num_rets; i++) res.ret_patches[i] = sc->ret_patches[i];
        for (uint32_t i = 0; i < num_labels; i++) res.labels[i] = sc->labels[i];
    }
#endif
};

#ifndef GPUCC_ARCH_D_ONLY
using FuncCompiler = FuncCompilerT<X64Asm>;

// ============================================================
// Arch C Persistent Work-Stealing Function Codegen Kernel
// (Processes Length-Sorted Function Jobs across ALL SMs simultaneously!)
// ============================================================
static __global__ void k_arch_c_func_codegen(
    TokenStreamSoA ts,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx, // sorted descending by tok_len!
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,             // atomic work-stealing counter
    FuncScratch* __restrict__ d_scratches,         // [total_workers]
    uint8_t* __restrict__ d_code_arena,
    uint32_t* __restrict__ d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap)
{
    uint32_t wid = blockIdx.x * blockDim.x + threadIdx.x;
    FuncScratch* my_sc = &d_scratches[wid];

    while (true) {
        uint32_t slot = atomicAdd(d_next_job, 1u);
        if (slot >= num_jobs) break;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        FuncJob& fj = d_jobs[jid];

        // Estimate generous code & reloc slice from function token count (typically ~12 bytes/token!)
        uint32_t est_code = fj.tok_len * 28u + 4096u;
        if (est_code > 4 * 1024 * 1024u) est_code = 4 * 1024 * 1024u;
        uint32_t est_rel  = fj.tok_len / 2u + 256u;

        uint32_t code_off = atomicAdd(d_code_bump, (est_code + 15u) & ~15u);
        uint32_t rel_off  = atomicAdd(d_reloc_bump, est_rel);
        if (code_off + est_code > code_arena_cap || rel_off + est_rel > reloc_arena_cap) {
            fj.error_code = -99;
            continue;
        }

        FuncCompiler fc{};
        fc.cur = {&ts, fj.body_start, fj.body_end + 1, &my_sc->dscr};
        fc.env = &d_envs[fj.tu_id];
        fc.a   = {d_code_arena + code_off, 0, est_code, d_reloc_arena + rel_off, 0, est_rel, false};
        fc.sc  = my_sc;
        my_sc->dscr.init(); my_sc->if_jmp_sp = 0;
        fc.func_sym_id  = fj.sym_id;
        fc.func_type_id = fj.type_id;

        fc.compile_function();

        fj.code_off    = code_off;
        fj.code_len    = fc.a.pos;
        fj.reloc_off   = rel_off;
        fj.reloc_count = (fc.a.num_relocs <= est_rel) ? fc.a.num_relocs : est_rel;
        fj.error_code  = fc.a.overflow ? -98 : fc.err_code;
    }
}
#endif // !GPUCC_ARCH_D_ONLY
