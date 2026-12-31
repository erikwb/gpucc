#pragma once
#include "common.cuh"

// ============================================================
// C99 Type System, Struct/Union/Bitfield & SysV AMD64 ABI Layout
// ============================================================

enum TypeKind : uint8_t {
    TY_VOID = 0,
    TY_BOOL,
    TY_I8,
    TY_U8,
    TY_I16,
    TY_U16,
    TY_I32,
    TY_U32,
    TY_I64,
    TY_U64,
    TY_F32,
    TY_F64,
    TY_F80,     // long double (16-byte LP64 storage, computed via double)
    TY_PTR,
    TY_ARRAY,
    TY_FUNC,
    TY_STRUCT,
    TY_UNION,
    TY_ENUM,
    TY_VA_LIST, // __builtin_va_list (24-byte SysV struct[1] array!)
    TY_I128,    // __int128 (16-byte SysV SYSV_INT+SYSV_INT)
    TY_U128,    // unsigned __int128 / __uint128_t (16-byte SysV SYSV_INT+SYSV_INT)
    TY_FP16,    // __fp16 promotes to float in arithmetic
    TY_F16      // _Float16
};

// Builtin fixed type IDs in every TU's type pool
enum BuiltinTypeId : uint32_t {
    TID_VOID    = 0,
    TID_BOOL    = 1,
    TID_I8      = 2,
    TID_U8      = 3,
    TID_I16     = 4,
    TID_U16     = 5,
    TID_I32     = 6,
    TID_U32     = 7,
    TID_I64     = 8,
    TID_U64     = 9,
    TID_F32     = 10,
    TID_F64     = 11,
    TID_F80     = 12,
    TID_VOIDPTR = 13,
    TID_CHARPTR = 14,
    TID_VA_LIST = 15,
    TID_I128    = 16,
    TID_U128    = 17,
    TID_FP16    = 18,
    TID_F16     = 19,
    TID_FIRST_CUSTOM = 20
};

struct TypeRec {
    uint8_t  kind;
    uint8_t  is_unsigned;
    uint8_t  is_variadic;    // for TY_FUNC
    uint8_t  is_complete;    // for TY_STRUCT / TY_UNION / TY_ARRAY
    uint8_t  is_packed;      // __attribute__((packed))
    uint8_t  is_atomic : 1;  // AArch64 _Atomic scalar
    uint8_t  is_vla : 3;     // C99 VLA
    uint8_t  addr_space : 4; // 0=normal, 1=__seg_gs, 2=__seg_fs
    uint16_t align;
    uint32_t size;
    uint32_t base;           // pointee / element / return type
    union {
        uint32_t array_len;       // TY_ARRAY
        uint32_t definition_end = 0;  // token after a struct/union/enum body, zero for a forward tag
    };
    uint32_t members_start;  // start in FieldRec[] (structs/unions) or ParamRec[] (funcs)
    uint32_t members_count;
    uint32_t ptr_tid;        // cached pointer-to-this type ID (UINT32_MAX if none) for O(1) tu_make_ptr dedup!
};

struct FieldRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    uint32_t offset;         // byte offset in struct/union
    uint8_t  bit_offset;     // bit offset within storage unit (0..63)
    uint8_t  bit_width;      // 0 = normal field, >0 = bitfield width in bits
    uint8_t  is_anon;
    uint8_t  pad; // packed request (1) before layout, zero-width separator (2) after
    uint32_t count_field; // one-based index in env.fields for counted_by
};

static constexpr uint32_t A64_MAX_ARGS = 64;

struct FuncParamRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
};

// Symbol kinds in TU's top-level symbol table
enum SymKind : uint8_t {
    SYM_VAR     = 0,
    SYM_FUNC    = 1,
    SYM_TYPEDEF = 2,
    SYM_ENUMVAL = 3,
    SYM_TAG     = 4   // struct/union/enum tag
};

enum SymLinkage : uint8_t {
    LINK_EXTERN = 0, // external declaration (not yet defined in this TU)
    LINK_GLOBAL = 1, // defined with global linkage
    LINK_STATIC = 2, // defined with internal (static) linkage
    LINK_LOCAL  = 3  // function-local variable
};

enum SymSection : uint16_t {
    SEC_UNDEF  = 0,
    SEC_TEXT   = 1,
    SEC_RODATA = 2,
    SEC_DATA   = 3,
    SEC_BSS    = 4,
    SEC_FIRST_CUSTOM = 5, // indices >= 5 map to env.custom_secs[sec - 5]
    SEC_REGVAR = 65535      // global register variable (`register T x asm("rsp")`), no storage!
};

// Bound the shared scratch space of k_elf_emit_tus. Preserve the smaller
// x86 allocation for large batches and precompiled headers.
static constexpr uint32_t X86_CUSTOM_SECS_TU = 250;
static constexpr uint32_t X86_CDATA_ITEMS_TU = 512;
static constexpr uint32_t MAX_CUSTOM_SECS_TU = 2048;
// Five per-section arrays plus the fixed scratch in k_elf_emit_tus
// must fit in CUDA's 48 KiB static shared memory budget.
static_assert(5 * sizeof(uint32_t) * MAX_CUSTOM_SECS_TU + 2048 <= 48 * 1024);
static_assert(MAX_CUSTOM_SECS_TU + SEC_FIRST_CUSTOM <= 4096, "RelocRec source section overflow");
static constexpr uint32_t MAX_CDATA_ITEMS_TU = 2 * MAX_CUSTOM_SECS_TU;

struct CustomSecRec {
    uint64_t name_hash;
    uint32_t name_off;   // byte offset in d_src (unquoted)
    uint32_t name_len;
    uint8_t  is_exec;    // SHF_ALLOC | SHF_EXECINSTR
    uint8_t  is_write;   // SHF_WRITE (0 => read-only SHF_ALLOC)
    uint8_t  is_nobits;  // SHT_NOBITS (.bss*)
    uint8_t  is_tls : 1;
    uint8_t  asm_data : 1;
    uint8_t  merge_strings : 1;
    uint32_t align;      // max alignment of items in this section
    uint32_t size;       // computed in k_elf_layout_tus
    uint32_t reloc_cnt;  // computed in k_elf_layout_tus
};

struct CustomDataItem {
    uint32_t sym_id;     // symbol index in env.syms
    uint32_t data_off;   // source offset in env.data (UINT32_MAX if nobits/zero)
    uint32_t size;
    uint32_t align;
    uint32_t sec_off;    // packed offset inside custom section (computed in k_elf_layout_tus)
    uint16_t sec_idx;    // custom section index (0..MAX_CUSTOM_SECS_TU-1)
    uint8_t  pad[2];
};

struct SymRec {
    uint64_t name_hash;
    uint32_t name_off;      // byte offset in d_src (or sym_name_buf if synthetic)
    uint32_t name_len;
    uint32_t type_id;
    uint8_t  kind;          // SymKind
    uint8_t  linkage;       // SymLinkage
    uint16_t section;       // SymSection (0..4 standard, >=5 custom)
    uint8_t  is_referenced; // set if referenced in global initializer (keeps static inline alive!)
    uint8_t  is_weak;       // __attribute__((weak)) -> STB_WEAK
    uint8_t  is_alias;      // __attribute__((alias("...")))
    uint8_t  is_inline_asm; // small `static inline` function containing `asm` (inlined at call sites!)
    uint8_t  is_defined : 1;
    uint8_t  no_return : 1; // direct calls have no normal successor
    uint8_t  elf_visibility : 3; // zero inherits -fvisibility, nonzero is ELF st_other + 1
    uint8_t  read_only : 1;
    uint8_t  no_stack_protector : 1;
    uint8_t  retain_object : 1; // used or volatile on any file-scope declaration
    uint8_t  prior_declaration : 1; // function prototype seen before its definition
    uint8_t  explicit_align : 1; // suppress target-specific object overalignment
    uint8_t  compound_literal : 1;
    uint8_t  is_tls : 1;
    uint8_t  used_object : 1; // explicit used attribute, independent of volatile
    uint8_t  explicit_section : 1; // section(".data") also uses the initializer arena
    uint8_t  inline_tu_mut : 1; // is_inline_asm 1/4 helper mutates TU rodata/data/syms
    uint16_t object_align;
    int64_t  val;           // enum value, or byte offset in section, or stack offset
    int32_t  next_hash;     // hash chain link (-1 if end)
    uint32_t asm_name_off;  // optional __asm__("...") override in d_src (0 if none)
    uint32_t asm_name_len;
    uint32_t alias_off;     // optional __attribute__((alias("..."))) target in d_src
    uint32_t alias_len;
    uint32_t body_start;    // token range for small `static inline` asm helpers
    uint32_t body_end;
    uint32_t elf_size;
};
static_assert(offsetof(SymRec, is_referenced) % 4 == 0, "atomic reference flags must be aligned");

// ============================================================
// Per-TU Environment (Types, Fields, Params, Top-Level Symbols, Data/Rodata/BSS)
// ============================================================
static constexpr uint32_t TU_SYM_HASH_CAP = 16384; // power of 2 (2x fewer collisions on Linux!)

// Compact ~8.6 KB SMEM hot-cache for Decl pass typedef/tag/sym lookups + ConstEval stack (7 blocks/SM + 64KB L1D!)
static constexpr uint32_t DHC_SYM_CAP = 256; // power of 2
static constexpr uint32_t DHC_TAG_CAP = 128; // power of 2

struct DeclHotCache {
    uint64_t sym_h[DHC_SYM_CAP];
    uint32_t sym_meta[DHC_SYM_CAP]; // (len << 8) | kind (0 if empty; kind=0xFF if negative/not-found)
    int32_t  sym_id[DHC_SYM_CAP];
    uint32_t sym_tid[DHC_SYM_CAP];  // cached type_id (for SYM_TYPEDEF / SYM_VAR / SYM_FUNC)

    uint64_t tag_h[DHC_TAG_CAP];
    uint32_t tag_len[DHC_TAG_CAP];  // 0 if empty
    int32_t  tag_id[DHC_TAG_CAP];
    uint32_t tag_tid[DHC_TAG_CAP];  // cached type_id of struct/union/enum tag

    int64_t  ce_vals[64];
    uint8_t  ce_ops[64];
    uint8_t  ce_vct[64];
};

struct TuEnv {
    TypeRec*      types;
    uint32_t      num_types;
    uint32_t      max_types;

    FieldRec*     fields;
    uint32_t      num_fields;
    uint32_t      max_fields;

    FuncParamRec* params;
    uint32_t      num_params;
    uint32_t      max_params;

    SymRec*       syms;
    uint32_t      num_syms;
    uint32_t      max_syms;
    int32_t*      sym_hash;     // [TU_SYM_HASH_CAP] for identifiers (vars/funcs/typedefs/enums)
    int32_t*      tag_hash;     // [TU_SYM_HASH_CAP] for struct/union/enum tags

    // TU static data sections (populated in decl pass AND atomically by function threads for strings/static locals!)
    uint8_t*      rodata;
    uint32_t      rodata_size;
    uint32_t      rodata_cap;

    uint8_t*      data;
    uint32_t      data_size;
    uint32_t      data_cap;

    uint32_t      bss_size;
    uint32_t      field_scratch_exhausted;
    uint32_t      param_scratch_exhausted;
    uint32_t      num_compound_literals;
    uint32_t      storage_exhausted; // sticky failure across parallel initializer allocations
    uint32_t      expression_exhausted; // sticky across declaration and function workers
    uint32_t      invalid_top_asm;   // file-scope errors survive dead-function pruning

    RelocRec*     data_relocs;
    uint32_t      num_data_relocs;
    uint32_t      max_data_relocs;

    // Synthetic name buffer (for static locals inside functions: "fn$L$N")
    char*         synth_names;
    uint32_t      synth_used;
    uint32_t      synth_cap;

    // 1 during single-threaded per-TU Decl pass (zero atomics/threadfence/volatile!), 0 during parallel codegen
    uint32_t      single_threaded;
    uint32_t      sym_hash_ro;    // 1 during parallel Phase 3B (sym_hash is immutable -> L1D-cached non-volatile reads!)
    uint32_t      parse_canon_mode; // 1 during parallel AArch64 ParseIR (header-tagged rodata/data, append-only custom_secs)
    uint64_t      compile_flags;
    A64Warnings   warnings;

    // Arbitrary ELF custom sections (__attribute__((section("..."))))
    CustomSecRec*   custom_secs;
    uint32_t        num_custom_secs;
    uint32_t        max_custom_secs;
    CustomDataItem* cdata_items;
    uint32_t        num_cdata_items;
    uint32_t        max_cdata_items;

    // GPU-instantiated inline & file-scope GAS assembly pool (used only when has_real_asm != 0)
    char*           asm_text;
    uint32_t        asm_text_used;
    uint32_t        asm_text_cap;
    uint32_t        top_asm_offs[64];
    uint32_t        top_asm_lens[64];
    uint32_t        num_top_asms;
    uint32_t        has_real_asm;
    DeclHotCache*   hot_cache;      // optional SMEM hot-cache active only during k_arch_d_decl_pass!
    const char*     wave_src;       // always points to current wave's ts.d_src!
    const char*     pch_src;        // points to shared Multi-PCH pch_ts.d_src (for 0x40000000u offsets!)
    uint8_t         pack_align;     // active #pragma pack(N) alignment cap (0 = natural)
    uint8_t         pack_sp;        // #pragma pack(push/pop) stack depth
    uint8_t         pack_stk[8];
    uint8_t         symbols_exhausted; // warp reservations clamp num_syms at max_syms
};

// ============================================================
// Type Pool & C99 Type Rule Helpers (__device__)
// ============================================================
__device__ inline void tu_init_builtin_types(TuEnv& env) {
    auto set = [&](uint32_t id, uint8_t k, uint8_t u, uint32_t sz, uint16_t al, uint32_t base = 0) {
        TypeRec& t = env.types[id];
        t.kind = k; t.is_unsigned = u; t.is_variadic = 0; t.is_complete = (k != TY_VOID);
        t.is_packed = 0; t.is_atomic = 0; t.is_vla = 0; t.addr_space = 0; t.align = al; t.size = sz; t.base = base;
        t.array_len = 0; t.members_start = 0; t.members_count = 0; t.ptr_tid = UINT32_MAX;
    };
    set(TID_VOID,    TY_VOID,  0, 0,  1);
    set(TID_BOOL,    TY_BOOL,  1, 1,  1);
    set(TID_I8,      TY_I8,    0, 1,  1);
    set(TID_U8,      TY_U8,    1, 1,  1);
    set(TID_I16,     TY_I16,   0, 2,  2);
    set(TID_U16,     TY_U16,   1, 2,  2);
    set(TID_I32,     TY_I32,   0, 4,  4);
    set(TID_U32,     TY_U32,   1, 4,  4);
    set(TID_I64,     TY_I64,   0, 8,  8);
    set(TID_U64,     TY_U64,   1, 8,  8);
    set(TID_F32,     TY_F32,   0, 4,  4);
    set(TID_F64,     TY_F64,   0, 8,  8);
    set(TID_F80,     TY_F80,   0, 16, 16);
    set(TID_VOIDPTR, TY_PTR,   1, 8,  8, TID_VOID);
    set(TID_CHARPTR, TY_PTR,   1, 8,  8, TID_I8);
    // AAPCS64 va_list is a struct passed by value via a caller-owned
    // copy. SysV AMD64 uses an array of one struct, decaying to a pointer.
    if (env.compile_flags & CF_AARCH64) set(TID_VA_LIST, TY_STRUCT, 0, 32, 8);
    else set(TID_VA_LIST, TY_VA_LIST, 0, 24, 8);
    set(TID_I128,    TY_I128,    0, 16, 16);
    set(TID_U128,    TY_U128,    1, 16, 16);
    set(TID_FP16,    TY_FP16,    0, 2, 2);
    set(TID_F16,     TY_F16,     0, 2, 2);
    env.types[TID_VOID].ptr_tid = TID_VOIDPTR;
    env.types[TID_I8].ptr_tid   = TID_CHARPTR;
    env.num_types = TID_FIRST_CUSTOM;
}

__device__ __forceinline__ uint32_t tu_alloc_type(TuEnv& env, TypeRec tr) {
    tr.ptr_tid = UINT32_MAX;
    uint32_t id = env.single_threaded ? (env.num_types++) : atomicAdd(&env.num_types, 1u);
    if (id < env.max_types) {
        env.types[id] = tr;
        return id;
    }
    return TID_I32;
}

__device__ __forceinline__ uint32_t tu_make_atomic(TuEnv& env, uint32_t tid) {
    if (env.types[tid].is_atomic) return tid;
    TypeRec tr = env.types[tid];
    tr.is_atomic = 1;
    return tu_alloc_type(env, tr);
}

__device__ __forceinline__ uint32_t tu_make_ptr(TuEnv& env, uint32_t base) {
    if (base == TID_VOID) return TID_VOIDPTR;
    if (base == TID_I8)   return TID_CHARPTR;
    if (base < env.max_types) {
        uint32_t cached = env.single_threaded ? env.types[base].ptr_tid
                                              : *((const volatile uint32_t*)&env.types[base].ptr_tid);
        if (cached >= TID_VOIDPTR && cached != UINT32_MAX && cached < env.max_types) {
            if (!env.single_threaded) __threadfence();
            return cached;
        }
    }
    TypeRec t{};
    t.kind = TY_PTR; t.is_unsigned = 1; t.is_complete = 1; t.size = 8; t.align = 8; t.base = base;
    uint32_t id = tu_alloc_type(env, t);
    if (base < env.max_types && id != TID_I32) {
        if (env.single_threaded) {
            env.types[base].ptr_tid = id;
        } else {
            __threadfence();
            uint32_t prev = atomicCAS(&env.types[base].ptr_tid, UINT32_MAX, id);
            if (prev >= TID_VOIDPTR && prev != UINT32_MAX && prev < env.max_types) {
                __threadfence();
                return prev;
            }
        }
    }
    return id;
}

__device__ __forceinline__ uint32_t tu_make_addr_space(TuEnv& env, uint32_t tid, uint8_t as) {
    if (as == 0 || tid >= env.max_types) return tid;
    if (env.types[tid].addr_space == as) return tid;
    TypeRec tr = env.types[tid];
    tr.addr_space = as;
    tr.ptr_tid = UINT32_MAX;
    return tu_alloc_type(env, tr);
}

__device__ __forceinline__ uint32_t tu_make_array(TuEnv& env, uint32_t elem, uint32_t len, bool complete) {
    const TypeRec& et = env.types[elem];
    TypeRec t{};
    t.kind = TY_ARRAY; t.is_complete = complete ? 1 : 0;
    t.align = et.align ? et.align : 1;
    t.size  = complete ? (et.size * len) : 0;
    t.base  = elem;
    t.array_len = len;
    return tu_alloc_type(env, t);
}

__device__ __forceinline__ bool ty_is_int(const TypeRec& t) {
    return (t.kind >= TY_BOOL && t.kind <= TY_U64) || t.kind == TY_ENUM;
}
__device__ __forceinline__ bool ty_is_half(const TypeRec& t) {
    return t.kind == TY_FP16 || t.kind == TY_F16;
}
__device__ __forceinline__ bool ty_is_float(const TypeRec& t) {
    return t.kind == TY_F32 || t.kind == TY_F64 || t.kind == TY_F80 || ty_is_half(t);
}
__device__ __forceinline__ bool ty_is_arith(const TypeRec& t) {
    return ty_is_int(t) || ty_is_float(t);
}
__device__ __forceinline__ bool ty_is_ptr(const TypeRec& t) {
    return t.kind == TY_PTR;
}
__device__ __forceinline__ bool ty_is_scalar(const TypeRec& t) {
    return ty_is_arith(t) || t.kind == TY_PTR;
}
__device__ __forceinline__ bool ty_is_agg(const TypeRec& t) {
    return t.kind == TY_STRUCT || t.kind == TY_UNION || t.kind == TY_I128 || t.kind == TY_U128;
}

// C99 Integer Promotion
__device__ __forceinline__ uint32_t ty_int_promote(const TuEnv& env, uint32_t tid) {
    uint8_t k = env.types[tid].kind;
    if (k == TY_BOOL || k == TY_I8 || k == TY_U8 || k == TY_I16 || k == TY_U16) return TID_I32;
    if (k == TY_ENUM) return env.types[tid].is_unsigned ? TID_U32 : TID_I32;
    return tid;
}

// C99 Usual Arithmetic Conversions
__device__ __forceinline__ uint32_t ty_usual_arith(const TuEnv& env, uint32_t t1, uint32_t t2) {
    uint8_t k1 = env.types[t1].kind, k2 = env.types[t2].kind;
    if (k1 == TY_F80 || k2 == TY_F80) return TID_F80;
    if (k1 == TY_F64 || k2 == TY_F64) return TID_F64;
    if (k1 == TY_F32 || k2 == TY_F32 || k1 == TY_FP16 || k2 == TY_FP16) return TID_F32;
    if (k1 == TY_F16 || k2 == TY_F16) return TID_F16;
    t1 = ty_int_promote(env, t1);
    t2 = ty_int_promote(env, t2);
    k1 = env.types[t1].kind; k2 = env.types[t2].kind;
    if (k1 == TY_U64 || k2 == TY_U64) return TID_U64;
    if (k1 == TY_I64 || k2 == TY_I64) return TID_I64;
    if (k1 == TY_U32 || k2 == TY_U32) return TID_U32;
    return TID_I32;
}

// Array/Function decay to pointer
__device__ __forceinline__ uint32_t ty_decay(TuEnv& env, uint32_t tid) {
    uint8_t k = env.types[tid].kind;
    if (k == TY_ARRAY) return tu_make_ptr(env, env.types[tid].base);
    if (k == TY_FUNC)  return tu_make_ptr(env, tid);
    if (k == TY_VA_LIST) return TID_VOIDPTR;
    return tid;
}

// ============================================================
// SysV AMD64 ABI Struct Passing/Return Classifier
// ============================================================
enum SysvEightbyte : uint8_t {
    SYSV_NO_CLASS = 0,
    SYSV_INT      = 1,
    SYSV_SSE      = 2,
    SYSV_MEM      = 3
};

struct SysvClass {
    uint8_t lo; // bytes [0..7]
    uint8_t hi; // bytes [8..15]
    uint8_t n_eightbytes; // 0 if MEM, 1 if <=8B, 2 if 9..16B
};

__device__ inline void sysv_merge_field(const TuEnv& env, uint32_t tid, uint32_t base_off, uint8_t cls[2], int depth = 0) {
    if (depth > 8 || tid >= env.max_types) return;
    const TypeRec& t = env.types[tid];
    if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
        for (uint32_t i = 0; i < t.members_count && t.members_start + i < env.max_fields; i++) {
            const FieldRec& f = env.fields[t.members_start + i];
            sysv_merge_field(env, f.type_id, base_off + f.offset, cls, depth + 1);
        }
        return;
    }
    if (t.kind == TY_ARRAY) {
        const TypeRec& et = env.types[t.base];
        for (uint32_t i = 0; i < t.array_len && i < 16; i++) {
            sysv_merge_field(env, t.base, base_off + i * et.size, cls, depth + 1);
        }
        return;
    }
    uint8_t c = ty_is_float(t) ? SYSV_SSE : SYSV_INT;
    if (t.kind == TY_F80) c = SYSV_MEM;
    uint32_t eb = base_off / 8;
    if (eb < 2) {
        if (cls[eb] == SYSV_NO_CLASS) cls[eb] = c;
        else if (cls[eb] != c) {
            if (cls[eb] == SYSV_MEM || c == SYSV_MEM) cls[eb] = SYSV_MEM;
            else cls[eb] = SYSV_INT;
        }
    }
}

__device__ inline SysvClass classify_sysv_agg(const TuEnv& env, uint32_t tid) {
    const TypeRec& t = env.types[tid];
    if (t.size == 0) return {SYSV_NO_CLASS, SYSV_NO_CLASS, 0};
    if (t.size > 16) return {SYSV_MEM, SYSV_MEM, 0};
    uint8_t cls[2] = {SYSV_NO_CLASS, SYSV_NO_CLASS};
    sysv_merge_field(env, tid, 0, cls);
    if (cls[0] == SYSV_MEM || cls[1] == SYSV_MEM) return {SYSV_MEM, SYSV_MEM, 0};
    if (cls[0] == SYSV_NO_CLASS) cls[0] = SYSV_INT;
    uint8_t n = (t.size > 8) ? 2 : 1;
    if (n == 2 && cls[1] == SYSV_NO_CLASS) cls[1] = SYSV_INT;
    return {cls[0], cls[1], n};
}

enum A64VectorOp : uint8_t {
    VQ_EOR, VQ_ADD_4S, VQ_REV32_8H, VQ_SHL_4S, VQ_SRI_4S, VQ_TRN1_4S, VQ_TRN2_4S,
    VQ_ADD_2D, VQ_MUL_4S, VQ_UZP1_4S, VQ_UZP2_4S, VQ_USHR_2D, VQ_XTN_2D, VQ_SHRN_2D, VQ_UMLAL_2S,
    VQ_EOR3
};

__device__ inline bool a64_vector_narrows(A64VectorOp op) {
    return op==VQ_XTN_2D || op==VQ_SHRN_2D;
}

__device__ inline bool a64_vector_unary(A64VectorOp op) {
    return op==VQ_REV32_8H || op==VQ_SHL_4S || op==VQ_USHR_2D || a64_vector_narrows(op);
}

// The built-in NEON header uses two reserved fields to describe one
// 128-bit vector. Other 16-byte structs follow the normal composite ABI.
__device__ inline bool a64_vector(const TuEnv& env, const TypeRec& t) {
    if (!(env.compile_flags & CF_AARCH64) || t.kind != TY_STRUCT ||
        t.size != 16 || t.members_count != 2 || t.members_start + 1 >= env.max_fields) return false;
    const FieldRec* f = env.fields + t.members_start;
    return f[0].type_id == TID_U64 && f[1].type_id == TID_U64 &&
           f[0].name_hash == fnv1a_hash("__gpucc_neon_lo", 15) &&
           f[1].name_hash == fnv1a_hash("__gpucc_neon_hi", 15);
}

// A 64-bit short vector travels in a D register. An ordinary struct
// wrapping a uint64_t or a pair of floats is not a vector operand.
__device__ inline bool a64_vector_d(const TuEnv& env, const TypeRec& t) {
    if (!(env.compile_flags & CF_AARCH64) || t.kind!=TY_STRUCT || !t.is_complete ||
        t.size!=8 || t.align!=8 || t.members_count!=1 || t.members_start>=env.max_fields)
        return false;
    const FieldRec& f=env.fields[t.members_start];
    return !f.offset && f.type_id==TID_U64 && f.name_hash==fnv1a_hash("__gpucc_neon_d",14);
}

// AAPCS64 homogeneous vector aggregates made from one array of
// short vectors consume one consecutive SIMD register per element.
__device__ inline unsigned a64_vector_count(const TuEnv& env, const TypeRec& t) {
    if (a64_vector(env,t)) return 1;
    if (!(env.compile_flags & CF_AARCH64) || t.kind != TY_STRUCT ||
        t.members_count != 1 || t.members_start >= env.max_fields) return 0;
    const FieldRec& f = env.fields[t.members_start];
    const TypeRec& a = env.types[f.type_id];
    if (f.offset || a.kind != TY_ARRAY || !a.array_len || a.array_len > 4 ||
        t.size != 16 * a.array_len || !a64_vector(env,env.types[a.base])) return 0;
    return a.array_len;
}

// HFAs are classified by their scalar leaves. Check one element of
// each fixed array, since all repetitions have the same layout. Bound
// nesting as for the integer-member walk below.
static __device__ __noinline__ bool a64_hfa_members(
    const TuEnv& env, const TypeRec& t, unsigned width, unsigned depth, bool* separator)
{
    if (!depth || !t.is_complete || !t.size || t.align!=width ||
        t.members_start>=env.max_fields || t.members_count>env.max_fields-t.members_start)
        return false;
    unsigned offset=0;
    for (unsigned i=0; i<t.members_count; ++i) {
        const FieldRec& f=env.fields[t.members_start+i];
        // A zero-width bit-field affects layout but contributes no leaf.
        if (f.pad==2) {
            if (separator) *separator=true;
            continue;
        }
        if (f.offset!=offset || f.type_id>=env.max_types) return false;
        const TypeRec* elem=&env.types[f.type_id];
        if (!elem->size || elem->size>t.size-offset) return false;
        offset+=elem->size;
        unsigned remaining=depth;
        while (elem->kind==TY_ARRAY) {
            if (remaining<=1 || !elem->is_complete || !elem->array_len ||
                elem->array_len>4 || elem->base>=env.max_types) return false;
            --remaining;
            const TypeRec& base=env.types[elem->base];
            if (base.size>elem->size || elem->size!=base.size*elem->array_len) return false;
            elem=&base;
        }
        if (elem->kind==TY_STRUCT) {
            if (!a64_hfa_members(env,*elem,width,remaining-1,separator)) return false;
        } else if (elem->size!=width || (elem->kind!=TY_F32 && elem->kind!=TY_F64)) return false;
    }
    return offset==t.size;
}

// AAPCS64 passes homogeneous FP aggregates in consecutive SIMD
// registers, even when the aggregate is larger than sixteen bytes.
__device__ inline unsigned a64_simd_count(const TuEnv& env, const TypeRec& t,
                                          bool* separator = nullptr) {
    if (!(env.compile_flags & CF_AARCH64) || t.kind!=TY_STRUCT || !t.is_complete ||
        !t.size || t.members_start>=env.max_fields || t.members_count>env.max_fields-t.members_start)
        return 0;
    if (unsigned vectors=a64_vector_count(env,t)) return vectors;
    if (a64_vector_d(env,t)) return 1;
    unsigned width=t.align;
    if ((width!=4 && width!=8) || t.size>4*width || t.size%width) return 0;
    return a64_hfa_members(env,t,width,12,separator) ? t.size/width : 0;
}

// Detect unions, short/128-bit vectors, packed FP leaves, or empty-aggregate
// members that `a64_simd_count` does not classify as HFA/HVA. Fail closed
// rather than misclassifying an HFA/HVA as an indirect argument.
static __device__ __noinline__ bool a64_has_unclassified_hfa_member(
    const TuEnv& env, const TypeRec& t, unsigned depth, bool packed, bool up_to_32)
{
    if (!depth) return true;
    if (a64_vector(env,t)) return true;
    if (up_to_32 && (t.kind==TY_UNION || a64_vector_d(env,t))) return true;
    if (up_to_32 && packed && (t.kind==TY_F32 || t.kind==TY_F64 || t.kind==TY_FP16)) return true;
    if (t.kind==TY_ARRAY)
        return (up_to_32 && !t.array_len) || t.base>=env.max_types ||
               a64_has_unclassified_hfa_member(env,env.types[t.base],depth-1,packed,up_to_32);
    if (t.kind!=TY_STRUCT && t.kind!=TY_UNION) return false;
    if ((up_to_32 && !t.size) || t.members_start>=env.max_fields || t.members_count>env.max_fields-t.members_start)
        return true;
    bool sub_packed = packed || t.is_packed;
    for (unsigned i=0; i<t.members_count; ++i) {
        const FieldRec& f = env.fields[t.members_start+i];
        if (f.pad==2) continue;
        if (f.type_id>=env.max_types) return true;
        const TypeRec& ft = env.types[f.type_id];
        bool f_packed = sub_packed || (t.align < ft.align);
        if (a64_has_unclassified_hfa_member(env,ft,depth-1,f_packed,up_to_32)) return true;
    }
    return false;
}

static __device__ __noinline__ bool a64_has_f80_member(
    const TuEnv& env, const TypeRec& t, unsigned depth)
{
    if (!depth || !t.size) return false;
    if (t.kind==TY_F80) return true;
    if (t.kind==TY_ARRAY)
        return t.array_len && t.base<env.max_types &&
               a64_has_f80_member(env,env.types[t.base],depth-1);
    if (t.kind!=TY_STRUCT && t.kind!=TY_UNION) return false;
    for (unsigned i=0; i<t.members_count && t.members_start+i<env.max_fields; ++i) {
        const FieldRec& f = env.fields[t.members_start+i];
        if ((!f.name_len && !f.is_anon) || f.type_id>=env.max_types) continue;
        if (a64_has_f80_member(env,env.types[f.type_id],depth-1)) return true;
    }
    return false;
}

// Return true if any reachable leaf in `t` is a floating-point scalar or SIMD
// vector (failing closed on depth exhaustion or OOB indices). A >16B composite
// with zero FP/vector members can never be an AAPCS64 HFA/HVA.
static __device__ __noinline__ bool a64_has_fp_or_vec_member(
    const TuEnv& env, const TypeRec& t, unsigned depth)
{
    if (!depth) return true;
    if (t.kind==TY_FP16 || t.kind==TY_F16 || t.kind==TY_F32 || t.kind==TY_F64 || t.kind==TY_F80 ||
        a64_vector(env,t) || a64_vector_d(env,t)) return true;
    if (t.kind==TY_ARRAY)
        return t.base>=env.max_types ||
               a64_has_fp_or_vec_member(env,env.types[t.base],depth-1);
    if (t.kind!=TY_STRUCT && t.kind!=TY_UNION) return false;
    if (t.members_start>=env.max_fields || t.members_count>env.max_fields-t.members_start)
        return true;
    for (unsigned i=0; i<t.members_count; ++i) {
        const FieldRec& f = env.fields[t.members_start+i];
        if (f.pad==2) continue;
        if (f.type_id>=env.max_types) return true;
        if (a64_has_fp_or_vec_member(env,env.types[f.type_id],depth-1)) return true;
    }
    return false;
}

// AAPCS64 passes any composite > 16 bytes that is not an HFA/HVA indirectly
// (by reference in x0..x7 / stack, or via x8 for return values), regardless
// of whether its members are integers or floating-point scalars.
// Composites > 64 bytes can never be HFAs/HVAs (max 4 elements of <= 16 bytes).
// For 17..64 bytes containing FP or SIMD vector members, reject packed/union/
// vector/empty HFA/HVA shapes that `a64_simd_count` does not classify.
__device__ inline bool a64_indirect_struct(const TuEnv& env, const TypeRec& t) {
    if ((t.kind!=TY_STRUCT && t.kind!=TY_UNION) || !t.is_complete || t.size<=16 || t.align>8) return false;
    if (&t==&env.types[TID_VA_LIST]) return true;
    if (a64_simd_count(env,t)) return false;
    if (a64_has_f80_member(env,t,12)) return false;
    if (t.size<=64 && a64_has_fp_or_vec_member(env,t,12) &&
        a64_has_unclassified_hfa_member(env,t,12,t.is_packed,t.size<=32)) return false;
    return true;
}

// AAPCS64 places a 128-bit integer at the next even register
// number or a 16-byte aligned stack address (rules C.8 and C.14).
__device__ inline bool a64_wide_int(const TuEnv& env, const TypeRec& t) {
    return (env.compile_flags & CF_AARCH64) && (t.kind==TY_I128 || t.kind==TY_U128);
}

// GNU C empty records occupy no AAPCS64 argument or result slots.
// Incomplete tag declarations do not have an ABI yet.
__device__ inline bool a64_empty_record(const TuEnv& env, const TypeRec& t) {
    return (env.compile_flags & CF_AARCH64) && t.is_complete && !t.size &&
           (t.kind==TY_STRUCT || t.kind==TY_UNION);
}

// For small integer composites AAPCS64 assigns one or two consecutive
// general registers. Keep rejecting unclassified FP aggregates.
__device__ inline bool a64_abi_type(const TuEnv& env, uint32_t tid) {
    const TypeRec& t = env.types[tid];
    if (!ty_is_agg(t)) return t.kind != TY_F80 && t.size <= 8;
    if (a64_simd_count(env,t)) return !(env.compile_flags & CF_NO_SSE);
    if (t.size > 16) return a64_indirect_struct(env,t);
    if (a64_wide_int(env,t)) return true;
    if (a64_empty_record(env,t)) return true;
    if (!t.size || t.align > 8) return false;
    SysvClass c = classify_sysv_agg(env, tid);
    return c.lo == SYSV_INT && (c.n_eightbytes == 1 || (c.n_eightbytes == 2 && c.hi == SYSV_INT));
}

// ============================================================
// Struct / Union Field Lookup (including recursive anonymous structs/unions!)
// ============================================================
__device__ __forceinline__ const char* tu_str_ptr(const TuEnv& env, const char* d_src, uint32_t off) {
    if (off & 0x80000000u) return env.synth_names + (off & 0x3FFFFFFFu);
    if ((off & 0x40000000u) && env.pch_src) return env.pch_src + (off & 0x3FFFFFFFu);
    return (env.wave_src ? env.wave_src : d_src) + off;
}

__device__ inline bool tu_find_field(
    const TuEnv& env, const char* src, uint32_t agg_tid,
    uint64_t name_hash, const char* name, uint32_t name_len,
    FieldRec& out_field, uint32_t& out_extra_offset, int depth = 0)
{
    if (depth > 8 || agg_tid >= env.max_types) return false;
    const TypeRec& t = env.types[agg_tid];
    if (t.kind != TY_STRUCT && t.kind != TY_UNION) return false;
    for (uint32_t i = 0; i < t.members_count && t.members_start + i < env.max_fields; i++) {
        const FieldRec& f = env.fields[t.members_start + i];
        if (!f.is_anon && f.name_hash == name_hash && f.name_len == name_len &&
            dev_streq(tu_str_ptr(env, src, f.name_off), f.name_len, name, name_len)) {
            out_field = f;
            out_extra_offset = 0;
            return true;
        }
        if (f.is_anon) {
            FieldRec sub{};
            uint32_t sub_off = 0;
            if (tu_find_field(env, src, f.type_id, name_hash, name, name_len, sub, sub_off, depth + 1)) {
                out_field = sub;
                out_extra_offset = f.offset + sub_off;
                return true;
            }
        }
    }
    return false;
}

// ============================================================
// Top-Level Symbol Table Lookup & Insert
// ============================================================
// Read-only / single-threaded fast lookup (full L1D caching, zero volatile!)
__device__ __forceinline__ int32_t tu_find_sym_ro(
    const TuEnv& env, const char* src, const int32_t* htab,
    uint64_t h, const char* name, uint32_t len)
{
    int32_t idx = htab[(uint32_t)(h & (TU_SYM_HASH_CAP - 1))];
    int steps = 0;
    while (idx >= 0 && (uint32_t)idx < env.max_syms && steps++ < 4096) {
        const SymRec& s = env.syms[idx];
        if (s.name_hash == h && s.name_len == len &&
            dev_streq(tu_str_ptr(env, src, s.name_off), s.name_len, name, len)) {
            return idx;
        }
        idx = s.next_hash;
    }
    return -1;
}

__device__ __forceinline__ void tu_hot_update_sym(
    TuEnv& env, uint64_t h, uint32_t len, int32_t sid, uint8_t kind, uint32_t tid)
{
    DeclHotCache* hc = env.hot_cache;
    if (env.single_threaded && hc && len > 0) {
        uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
        hc->sym_h[cs]    = h;
        hc->sym_meta[cs] = (len << 8) | (uint32_t)kind;
        hc->sym_id[cs]   = sid;
        hc->sym_tid[cs]  = tid;
    }
}

__device__ inline int32_t tu_find_sym(
    const TuEnv& env, const char* src, const int32_t* htab,
    uint64_t h, const char* name, uint32_t len)
{
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            if (htab == env.sym_hash) {
                uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
                uint32_t meta = hc->sym_meta[cs];
                if (hc->sym_h[cs] == h && (meta >> 8) == len) return hc->sym_id[cs];
                int32_t res = tu_find_sym_ro(env, src, htab, h, name, len);
                hc->sym_h[cs]    = h;
                hc->sym_meta[cs] = (len << 8) | (res >= 0 ? (uint32_t)env.syms[res].kind : 0xFFu);
                hc->sym_id[cs]   = res;
                hc->sym_tid[cs]  = (res >= 0) ? env.syms[res].type_id : 0u;
                return res;
            } else if (htab == env.tag_hash) {
                uint32_t cs = (uint32_t)(h & (DHC_TAG_CAP - 1u));
                if (hc->tag_h[cs] == h && hc->tag_len[cs] == len) return hc->tag_id[cs];
                int32_t res = tu_find_sym_ro(env, src, htab, h, name, len);
                hc->tag_h[cs]   = h;
                hc->tag_len[cs] = len;
                hc->tag_id[cs]  = res;
                hc->tag_tid[cs] = (res >= 0) ? env.syms[res].type_id : 0u;
                return res;
            }
        }
        return tu_find_sym_ro(env, src, htab, h, name, len);
    }
    if (env.sym_hash_ro && htab == env.sym_hash) {
        return tu_find_sym_ro(env, src, htab, h, name, len);
    }
    // Fast L1-cached lookup first: symbols inserted in Decl pass are immutable and never deleted!
    // Only fall back to volatile (L1-bypass) if not found (rare implicit extern added concurrently during ParseIR).
    int32_t ro_hit = tu_find_sym_ro(env, src, htab, h, name, len);
    if (ro_hit >= 0) return ro_hit;
    int32_t idx = *((const volatile int32_t*)&htab[(uint32_t)(h & (TU_SYM_HASH_CAP - 1))]);
    int steps = 0;
    while (idx >= 0 && (uint32_t)idx < env.max_syms && steps++ < 4096) {
        const SymRec& s = env.syms[idx];
        if (s.name_hash == h && s.name_len == len &&
            dev_streq(tu_str_ptr(env, src, s.name_off), s.name_len, name, len)) {
            return idx;
        }
        idx = *((const volatile int32_t*)&s.next_hash);
    }
    return -1;
}

// Zero-GDDR6-load typedef lookup on SMEM hot-cache hit!
__device__ __forceinline__ bool tu_lookup_typedef_tid(
    const TuEnv& env, const char* src, uint64_t h, const char* name, uint32_t len, uint32_t& out_tid)
{
    // Use the shared type-name lookup for declarations, casts and sizeof,
    // keeping these spellings ordinary identifiers on other targets.
    if (env.compile_flags & CF_AARCH64) {
        if (len==6 && h==fnv1a_hash("__fp16",6)) { out_tid=TID_FP16; return true; }
        if (len==8 && h==fnv1a_hash("_Float16",8)) { out_tid=TID_F16; return true; }
    }
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
            uint32_t meta = hc->sym_meta[cs];
            if (hc->sym_h[cs] == h && (meta >> 8) == len) {
                if ((meta & 0xFFu) == SYM_TYPEDEF) {
                    out_tid = hc->sym_tid[cs];
                    return true;
                }
                return false;
            }
            int32_t res = tu_find_sym_ro(env, src, env.sym_hash, h, name, len);
            uint32_t kd = (res >= 0) ? (uint32_t)env.syms[res].kind : 0xFFu;
            uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
            hc->sym_h[cs]    = h;
            hc->sym_meta[cs] = (len << 8) | kd;
            hc->sym_id[cs]   = res;
            hc->sym_tid[cs]  = td;
            if (kd == SYM_TYPEDEF) { out_tid = td; return true; }
            return false;
        }
    }
    int32_t sid = tu_find_sym(env, src, env.sym_hash, h, name, len);
    if (sid >= 0 && env.syms[sid].kind == SYM_TYPEDEF) {
        out_tid = env.syms[sid].type_id;
        return true;
    }
    return false;
}

// Zero-GDDR6-load struct/union/enum tag lookup on SMEM hot-cache hit!
__device__ __forceinline__ bool tu_lookup_tag_tid(
    const TuEnv& env, const char* src, uint64_t h, const char* name, uint32_t len, uint32_t& out_tid)
{
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            uint32_t cs = (uint32_t)(h & (DHC_TAG_CAP - 1u));
            if (hc->tag_h[cs] == h && hc->tag_len[cs] == len) {
                if (hc->tag_id[cs] >= 0) {
                    out_tid = hc->tag_tid[cs];
                    return true;
                }
                return false;
            }
            int32_t res = tu_find_sym_ro(env, src, env.tag_hash, h, name, len);
            uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
            hc->tag_h[cs]   = h;
            hc->tag_len[cs] = len;
            hc->tag_id[cs]  = res;
            hc->tag_tid[cs] = td;
            if (res >= 0) { out_tid = td; return true; }
            return false;
        }
    }
    int32_t sid = tu_find_sym(env, src, env.tag_hash, h, name, len);
    if (sid >= 0) {
        out_tid = env.syms[sid].type_id;
        return true;
    }
    return false;
}

__device__ inline int32_t tu_add_sym(
    TuEnv& env, int32_t* htab, const SymRec& rec)
{
    if (env.single_threaded) {
        uint32_t idx = env.num_syms++;
        if (idx >= env.max_syms) return -1;
        uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1));
        env.syms[idx] = rec;
        env.syms[idx].next_hash = htab[slot];
        htab[slot] = (int32_t)idx;
        DeclHotCache* hc = env.hot_cache;
        if (hc && rec.name_len > 0) {
            if (htab == env.sym_hash) {
                uint32_t cs = (uint32_t)(rec.name_hash & (DHC_SYM_CAP - 1u));
                hc->sym_h[cs]    = rec.name_hash;
                hc->sym_meta[cs] = (rec.name_len << 8) | (uint32_t)rec.kind;
                hc->sym_id[cs]   = (int32_t)idx;
                hc->sym_tid[cs]  = rec.type_id;
            } else if (htab == env.tag_hash) {
                uint32_t cs = (uint32_t)(rec.name_hash & (DHC_TAG_CAP - 1u));
                hc->tag_h[cs]   = rec.name_hash;
                hc->tag_len[cs] = rec.name_len;
                hc->tag_id[cs]  = (int32_t)idx;
                hc->tag_tid[cs] = rec.type_id;
            }
        }
        return (int32_t)idx;
    }
    uint32_t idx = atomicAdd(&env.num_syms, 1u);
    if (idx >= env.max_syms) return -1;
    env.syms[idx] = rec;
    env.syms[idx].next_hash = -1;
    uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1));
    // Proper lock-free CAS prepend with threadfence so readers NEVER see uninitialized next_hash!
    int32_t old = *((volatile int32_t*)&htab[slot]);
    for (int tries = 0; tries < 64; tries++) {
        env.syms[idx].next_hash = old;
        __threadfence();
        int32_t prev = atomicCAS(&htab[slot], old, (int32_t)idx);
        if (prev == old) break;
        old = prev;
    }
    return (int32_t)idx;
}

// Allocate aligned bytes in TU's .rodata / .data / .bss (aligns BOTH start offset AND size!)
__device__ inline uint32_t tu_alloc_aligned(TuEnv& env, uint32_t* size_ptr, uint32_t cap,
                                            uint32_t bytes, uint32_t align) {
    if (!align) align = 1;
    // Offset zero is valid. Record exhaustion separately, even if two
    // individually valid objects exceed the arena only in combination.
    // Avoid publishing an oversized cursor to other initializer workers.
    if (bytes <= cap && align <= cap) {
        uint32_t padded = bytes ? (bytes + align - 1u) & ~(align - 1u) : align;
        uint32_t old = *size_ptr;
        while (old <= cap) {
            uint32_t off = (old + align - 1u) & ~(align - 1u);
            if (off > cap || padded > cap-off) break;
            if (env.single_threaded) {
                *size_ptr = off + padded;
                return off;
            }
            uint32_t prev = atomicCAS(size_ptr,old,off+padded);
            if (prev == old) return off;
            old = prev;
        }
    }
    if (env.single_threaded) env.storage_exhausted = 1;
    else atomicExch(&env.storage_exhausted,1u);
    return 0;
}

__device__ inline uint32_t tu_alloc_tagged(
    TuEnv& env, uint32_t* size_ptr, uint32_t cap, uint8_t* buf, uint32_t bytes, uint32_t align)
{
    if (align == 0) align = 1u;
    if (buf && (align & (align - 1u)) == 0 && bytes <= 0x3FFFFFFFu) {
        uint32_t a = (align < 4u) ? 4u : align;
        uint32_t padded = bytes ? ((bytes + 3u) & ~3u) : 4u;
        uint32_t old = *size_ptr;
        while (old <= cap) {
            uint64_t off64 = ((uint64_t)old + 8ULL + (uint64_t)(a - 1u)) & ~((uint64_t)(a - 1u));
            if (off64 > cap || padded > cap - (uint32_t)off64) break;
            uint32_t off = (uint32_t)off64;
            uint32_t prev = atomicCAS(size_ptr, old, off + padded);
            if (prev == old) {
                uint32_t hdr[2] = {bytes, align};
                memcpy(buf + off - 8u, hdr, 8u);
                return off;
            }
            old = prev;
        }
    }
    atomicExch(&env.storage_exhausted, 1u);
    return 0u;
}

__device__ inline uint32_t tu_alloc_rodata(TuEnv& env, uint32_t bytes, uint32_t align) {
    if (env.parse_canon_mode && !env.single_threaded)
        return tu_alloc_tagged(env, &env.rodata_size, env.rodata_cap, env.rodata, bytes, align);
    return tu_alloc_aligned(env,&env.rodata_size, env.rodata_cap, bytes, align);
}

__device__ inline uint32_t tu_alloc_data(TuEnv& env, uint32_t bytes, uint32_t align) {
    if (env.parse_canon_mode && !env.single_threaded)
        return tu_alloc_tagged(env, &env.data_size, env.data_cap, env.data, bytes, align);
    return tu_alloc_aligned(env,&env.data_size, env.data_cap, bytes, align);
}

__device__ inline uint32_t tu_alloc_bss(TuEnv& env, uint32_t bytes, uint32_t align) {
    return tu_alloc_aligned(env,&env.bss_size, 0x7FFFFFFFu, bytes, align);
}

__device__ inline uint32_t tu_alloc_asm_text(TuEnv& env, uint32_t bytes) {
    if (!env.asm_text || bytes == 0) return UINT32_MAX;
    uint32_t off = env.single_threaded ? (env.asm_text_used += bytes, env.asm_text_used - bytes)
                                       : atomicAdd(&env.asm_text_used, bytes);
    if (off + bytes > env.asm_text_cap) return UINT32_MAX;
    return off;
}

__device__ inline uint32_t tu_alloc_synth(TuEnv& env, uint32_t bytes) {
    if (!env.synth_names || bytes == 0) return UINT32_MAX;
    uint32_t off = env.single_threaded ? (env.synth_used += bytes, env.synth_used - bytes)
                                       : atomicAdd(&env.synth_used, bytes);
    if (off + bytes > env.synth_cap) return UINT32_MAX;
    return off;
}

// Register or find custom ELF section (__attribute__((section("...")))) -> returns SymSection (1..4 or >=5)
__device__ inline uint16_t tu_get_or_add_custom_sec(
    TuEnv& env, const char* src, uint32_t name_off, uint32_t name_len,
    bool is_exec, bool is_const, bool is_nobits, uint32_t align,
    bool asm_data = false, bool merge_strings = false)
{
    if (name_len == 0) return is_exec ? SEC_TEXT : (is_nobits ? SEC_BSS : SEC_DATA);
    const char* nm = tu_str_ptr(env, src, name_off);
    if (name_len == 5 && dev_streq_cstr(nm, 5, ".text")) return SEC_TEXT;
    if (name_len == 7 && dev_streq_cstr(nm, 7, ".rodata")) return SEC_RODATA;
    if (name_len == 5 && dev_streq_cstr(nm, 5, ".data")) return SEC_DATA;
    if (name_len == 4 && dev_streq_cstr(nm, 4, ".bss")) return SEC_BSS;
    if (!env.custom_secs || env.max_custom_secs == 0) return is_exec ? SEC_TEXT : SEC_DATA;

    uint64_t h = fnv1a_hash(nm, name_len);
    // Determine write flag: writable unless exec or const-without-.data-prefix
    bool force_write = (name_len >= 5 && dev_streq_cstr(nm, 5, ".data")) ||
                       (name_len >= 4 && dev_streq_cstr(nm, 4, ".bss")) ||
                       (name_len >= 10 && dev_streq_cstr(nm, 10, ".init.data")) ||
                       (name_len >= 11 && dev_streq_cstr(nm, 11, ".init.setup")) ||
                       (name_len >= 8 && dev_streq_cstr(nm, 8, ".discard"));
    bool force_nobits = is_nobits && (name_len >= 4 && dev_streq_cstr(nm, 4, ".bss"));
    bool want_write = !asm_data && !is_exec && (force_write || !is_const);

    if (env.parse_canon_mode && !env.single_threaded) {
        uint32_t idx = atomicAdd(&env.num_custom_secs, 1u);
        if (idx >= env.max_custom_secs) {
            atomicExch(&env.storage_exhausted, 1u);
            return is_exec ? SEC_TEXT : SEC_DATA;
        }
        CustomSecRec& cs = env.custom_secs[idx];
        cs.name_hash = h;
        cs.name_off  = name_off;
        cs.name_len  = name_len;
        cs.is_exec   = is_exec ? 1 : 0;
        cs.is_write  = want_write ? 1 : 0;
        cs.is_nobits = force_nobits ? 1 : 0;
        cs.is_tls    = 0;
        cs.asm_data  = asm_data;
        cs.merge_strings = merge_strings;
        cs.align     = align ? align : 1;
        cs.size      = 0;
        cs.reloc_cnt = 0;
        return (uint16_t)(SEC_FIRST_CUSTOM + idx);
    }

    uint32_t cur_n = env.single_threaded ? env.num_custom_secs : *((volatile uint32_t*)&env.num_custom_secs);
    for (uint32_t i = 0; i < cur_n && i < env.max_custom_secs; i++) {
        CustomSecRec& cs = env.custom_secs[i];
        const char* cnm = tu_str_ptr(env, src, cs.name_off);
        if (cs.name_hash == h && cs.name_len == name_len && dev_streq(cnm, cs.name_len, nm, name_len)) {
            if (cs.asm_data != asm_data || cs.merge_strings != merge_strings) {
                if (env.single_threaded) env.invalid_top_asm = 1;
                else atomicExch(&env.invalid_top_asm,1u);
                return 0;
            }
            if (is_exec) cs.is_exec = 1;
            if (want_write) cs.is_write = 1;
            if (!force_nobits) cs.is_nobits = 0;
            if (align > cs.align) cs.align = align;
            return (uint16_t)(SEC_FIRST_CUSTOM + i);
        }
    }
    uint32_t idx = env.single_threaded ? (env.num_custom_secs++) : atomicAdd(&env.num_custom_secs, 1u);
    if (idx >= env.max_custom_secs) return is_exec ? SEC_TEXT : SEC_DATA;
    CustomSecRec& cs = env.custom_secs[idx];
    cs.name_hash = h;
    cs.name_off  = name_off;
    cs.name_len  = name_len;
    cs.is_exec   = is_exec ? 1 : 0;
    cs.is_write  = want_write ? 1 : 0;
    cs.is_nobits = force_nobits ? 1 : 0;
    cs.is_tls    = 0;
    cs.asm_data = asm_data;
    cs.merge_strings = merge_strings;
    cs.align     = align ? align : 1;
    cs.size      = 0;
    cs.reloc_cnt = 0;
    return (uint16_t)(SEC_FIRST_CUSTOM + idx);
}

// Structural type compatibility check (for C11 _Generic and __builtin_types_compatible_p)
__device__ inline bool ty_are_compatible(const TuEnv& env, uint32_t t1, uint32_t t2, int depth = 0) {
    if (t1 == t2) return true;
    if (depth > 8 || t1 >= env.max_types || t2 >= env.max_types) return false;
    const TypeRec& a = env.types[t1];
    const TypeRec& b = env.types[t2];
    if (a.kind == TY_ENUM && b.kind == (a.is_unsigned ? TY_U32 : TY_I32)) return true;
    if (b.kind == TY_ENUM && a.kind == (b.is_unsigned ? TY_U32 : TY_I32)) return true;
    if (a.kind != b.kind) return false;
    if (a.kind == TY_PTR) return ty_are_compatible(env, a.base, b.base, depth + 1);
    if (a.kind == TY_ARRAY) {
        if (a.is_complete && b.is_complete && a.array_len != b.array_len) return false;
        return ty_are_compatible(env, a.base, b.base, depth + 1);
    }
    if (a.kind == TY_STRUCT || a.kind == TY_UNION) return t1 == t2;
    if (a.kind == TY_FUNC) return ty_are_compatible(env, a.base, b.base, depth + 1) && a.members_count == b.members_count;
    return a.size == b.size && a.is_unsigned == b.is_unsigned;
}
