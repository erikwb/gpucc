#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(_err), (int)_err); \
        exit(1); \
    } \
} while (0)

struct GpuDevInfo {
    int    sm_count;
    int    cc_major;
    int    cc_minor;
    size_t vram_bytes;
};

inline const GpuDevInfo& gpu_dev_info() {
    static GpuDevInfo info = []() {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, dev);
        return GpuDevInfo{
            p.multiProcessorCount > 0 ? p.multiProcessorCount : 40,
            p.major,
            p.minor,
            p.totalGlobalMem
        };
    }();
    return info;
}

template <typename KernelT>
inline void gpu_prefer_max_l1(KernelT kernel) {
    if (gpu_dev_info().cc_major >= 7) {
        cudaFuncSetAttribute((const void*)kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxL1);
    }
}

// ============================================================
// Architecture Selection
// ============================================================
enum GpuArchMode : int {
    ARCH_A_TU_THREAD    = 0, // 1 TU per CUDA thread (naive SIMT baseline)
    ARCH_B_TU_WARP      = 1, // 1 TU per CUDA warp (warp-cooperative lex + sym)
    ARCH_C_FUNC_DIRECT  = 2, // Data-Parallel DFA Lexer + Structural Index + Length-Sorted 1-Thread-per-Func Direct Codegen
    ARCH_D_IR_PIPELINE  = 3, // Data-Parallel Frontend + Multi-Kernel IR (Parse->3AC IR, GPU Opt+RegAlloc, Parallel x86 Lower, Parallel ELF)
};

// Codegen / ABI compile flags (passed via CLI -> TuEnv::compile_flags)
enum CompileFlags : uint64_t {
    CF_NONE          = 0,
    CF_KERNEL_MODEL  = 1u << 0, // -mcmodel=kernel / -fno-PIE: direct RIP-rel PC32 (no GOTPCREL)
    CF_NO_SSE        = 1u << 1, // -mno-sse / -mno-sse2: never save XMM regs in variadic prologues!
    CF_A64_PAC_RET   = 1u << 4,
    CF_A64_PATCH_4_2 = 1u << 5,
    CF_VIS_HIDDEN    = 1u << 6,
    CF_ALIGN_8       = 1u << 7,
    CF_FUNC_SECTIONS = 1u << 8,
    CF_DATA_SECTIONS = 1u << 9,
    CF_A64_PIC       = 1u << 10,
    CF_AUTO_ZERO     = 1u << 11,
    CF_SHORT_WCHAR   = 1u << 13,
    CF_STACK_SYSREG  = 1u << 12, // aligned guard offset / 8 in bits 19..30
    CF_STACK_GLOBAL  = 1ull << 32,
    CF_A64_UNWIND    = 1ull << 33,
    CF_A64_AS_V85    = 1ull << 34, // assembler features only, not the C target
    CF_A64_CRYPTO    = 1ull << 35, // ARMv8 AES/PMULL and SHA extensions
    CF_C17           = 1ull << 36,
    CF_STRICT_ANSI   = 1ull << 37,
    CF_A64_NO_TAIL   = 1ull << 38,
    CF_A64_GNU       = 1ull << 39,
    CF_A64_V82       = 1ull << 40,
    CF_ALIGN_32      = 1ull << 41,
    CF_ALIGN_16      = 1ull << 42,
    CF_A64_DWARF4    = 1ull << 43,
    CF_ERR_IMPLICIT  = 1ull << 44,
    CF_A64_OPT_SIZE  = 1ull << 45,
    CF_ERR_RETURN    = 1ull << 46,
    CF_ERR_VLA       = 1ull << 47,
    CF_ERR_DATE_TIME = 1ull << 48,
    CF_FREESTANDING = 1ull << 51,
    CF_ERR_POINTER_ARITH = 1ull << 52,
    CF_ERR_INT_CONVERSION = 1ull << 53,
    CF_ERR_POINTER_TYPES = 1ull << 54,
    CF_ERR_IMPLICIT_INT = 1ull << 55,
    CF_ERR_ARRAY_DIV = 1ull << 58,
    CF_NO_BUILTIN_MEMCPY = 1ull << 59,
    CF_NO_BUILTIN_MEMSET = 1ull << 60,
    CF_NO_BUILTIN_MEMMOVE = 1ull << 62,
    CF_STACK_STRONG  = CF_STACK_SYSREG | CF_STACK_GLOBAL,
    CF_A64_OPT       = 1u << 14,
    CF_A64_TINY      = 1u << 15,
    CF_A64_OPT3      = 1u << 16,
    CF_STRICT_ALIGN  = 1u << 17,
    CF_NO_MATH_ERRNO = 1u << 18,
    CF_NO_BUILTIN    = 1u << 31,
    CF_AARCH64       = 1u << 3, // little-endian AArch64 (Linux ELF by default)
    CF_A64_COFF      = 1ull << 61, // bounded Windows ARM64 object output
    CF_UNSIGNED_CHAR = 1u << 2, // -funsigned-char: plain `char` is unsigned
};

__host__ __device__ constexpr unsigned function_alignment(uint64_t flags) {
    return flags & CF_ALIGN_8 ? 8 : flags & CF_ALIGN_32 ? 32 : 16;
}

// ============================================================
// Device utility functions
// ============================================================
__host__ __device__ __forceinline__ uint64_t fnv1a_hash(const char* s, uint32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

__host__ __device__ __forceinline__ bool dev_streq(const char* a, uint32_t alen, const char* b, uint32_t blen) {
    if (alen != blen) return false;
    for (uint32_t i = 0; i < alen; i++) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

__host__ __device__ __forceinline__ bool dev_streq_cstr(const char* a, uint32_t alen, const char* cstr) {
    uint32_t i = 0;
    for (; i < alen; i++) {
        if (cstr[i] == '\0' || a[i] != cstr[i]) return false;
    }
    return cstr[i] == '\0';
}

__host__ __device__ __forceinline__ uint32_t dev_strlen(const char* s) {
    uint32_t n = 0;
    while (s[n]) n++;
    return n;
}

__host__ __device__ __forceinline__ bool is_ident_start_ch(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$';
}

__host__ __device__ __forceinline__ bool is_ident_cont_ch(unsigned char c) {
    return is_ident_start_ch(c) || (c >= '0' && c <= '9');
}

__host__ __device__ __forceinline__ bool is_digit_ch(unsigned char c) {
    return (c >= '0' && c <= '9');
}

__host__ __device__ __forceinline__ bool is_xdigit_ch(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

__host__ __device__ __forceinline__ bool is_space_ch(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

__host__ __device__ __forceinline__ int decode_escape_char(const char* s, uint32_t& i, uint32_t end) {
    if (i >= end) return 0;
    char c = s[i++];
    switch (c) {
        case 'a': return '\a';
        case 'b': return '\b';
        case 'f': return '\f';
        case 'n': return '\n';
        case 'r': return '\r';
        case 't': return '\t';
        case 'v': return '\v';
        case '\\': return '\\';
        case '\'': return '\'';
        case '"': return '"';
        case '?': return '?';
        case 'e': return 27;
        case 'u': case 'U': case 'x': {
            uint32_t val = 0;
            uint32_t stop = (c == 'x') ? end : i + (c == 'u' ? 4u : 8u);
            while (i < end && i < stop && is_xdigit_ch((unsigned char)s[i])) {
                char d = s[i++];
                int v = (d >= '0' && d <= '9') ? (d - '0') :
                        (d >= 'a' && d <= 'f') ? (d - 'a' + 10) : (d - 'A' + 10);
                val = (val << 4) | v;
            }
            return val;
        }
        default:
            if (c >= '0' && c <= '7') {
                int val = c - '0';
                for (int k = 0; k < 2 && i < end && s[i] >= '0' && s[i] <= '7'; k++) {
                    val = (val << 3) | (s[i++] - '0');
                }
                return val;
            }
            return (unsigned char)c;
    }
}

// Decode a UTF-8 source character or a C escape in a wide literal.
__host__ __device__ inline uint32_t decode_wide_char(const char* s, uint32_t& i, uint32_t end) {
    unsigned c = (unsigned char)s[i++];
    if (c == '\\') return decode_escape_char(s, i, end);
    if (c < 128) return c;
    if (c < 0xc2 || c > 0xf4) return 0xfffd;
    unsigned n = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
    unsigned v = c & (0x3fu >> n);
    for (unsigned j = 0; j < n; j++) {
        if (i == end || (s[i] & 0xc0) != 0x80) return 0xfffd;
        v = (v << 6) | (s[i++] & 63);
    }
    if ((n == 2 && v < 0x800) || (n == 3 && v < 0x10000) ||
        (v >= 0xd800 && v <= 0xdfff) || v > 0x10ffff) return 0xfffd;
    return v;
}

// ============================================================
// Token Kinds (C99 + essential glibc/GNU compatibility tokens)
// ============================================================
enum TokKind : uint8_t {
    TK_EOF = 0,
    TK_IDENT,
    TK_INT,
    TK_FLOAT,
    TK_STR,
    TK_CHAR,

    // C99 Keywords
    TK_AUTO,
    TK_BOOL,        // _Bool
    TK_BREAK,
    TK_CASE,
    TK_CHAR_KW,
    TK_COMPLEX,     // _Complex
    TK_CONST,
    TK_CONTINUE,
    TK_DEFAULT,
    TK_DO,
    TK_DOUBLE,
    TK_ELSE,
    TK_ENUM,
    TK_EXTERN,
    TK_FLOAT_KW,
    TK_FOR,
    TK_GOTO,
    TK_IF,
    TK_INLINE,
    TK_INT_KW,
    TK_LONG,
    TK_REGISTER,
    TK_RESTRICT,
    TK_RETURN,
    TK_SHORT,
    TK_SIGNED,
    TK_SIZEOF,
    TK_STATIC,
    TK_STRUCT,
    TK_SWITCH,
    TK_TYPEDEF,
    TK_UNION,
    TK_UNSIGNED,
    TK_VOID,
    TK_VOLATILE,
    TK_WHILE,

    // Essential GNU / C11 / glibc keywords
    TK_ATTRIBUTE,      // __attribute__
    TK_EXTENSION,      // __extension__
    TK_ASM,            // __asm__ / __asm / asm
    TK_TYPEOF,         // __typeof__ / typeof
    TK_ALIGNOF,        // __alignof__ / _Alignof
    TK_ALIGNAS,        // _Alignas
    TK_STATIC_ASSERT,  // _Static_assert
    TK_NORETURN,       // _Noreturn
    TK_THREAD,         // __thread / _Thread_local
    TK_BUILTIN_VA_LIST,
    TK_BUILTIN_VA_START,
    TK_BUILTIN_VA_ARG,
    TK_BUILTIN_VA_END,
    TK_BUILTIN_VA_COPY,
    TK_BUILTIN_OFFSETOF,
    TK_BUILTIN_EXPECT,
    TK_BUILTIN_CONSTANT_P,
    TK_BUILTIN_UNREACHABLE,
    TK_BUILTIN_BSWAP16,
    TK_BUILTIN_BSWAP32,
    TK_BUILTIN_BSWAP64,
    TK_BUILTIN_CLZ,
    TK_BUILTIN_CLZLL,
    TK_BUILTIN_CTZ,
    TK_BUILTIN_CTZLL,
    TK_BUILTIN_POPCOUNT,
    TK_BUILTIN_POPCOUNTLL,
    TK_BUILTIN_INF,
    TK_BUILTIN_NAN,
    TK_GENERIC,             // _Generic
    TK_AUTO_TYPE,           // __auto_type
    TK_BUILTIN_CHOOSE_EXPR, // __builtin_choose_expr
    TK_BUILTIN_TYPES_COMPAT,// __builtin_types_compatible_p
    TK_BUILTIN_TRAP,        // __builtin_trap
    TK_BUILTIN_PREFETCH,    // __builtin_prefetch
    TK_BUILTIN_EXTRACT_RET, // __builtin_extract_return_addr
    TK_BUILTIN_FFS,         // __builtin_ffs
    TK_BUILTIN_FFSLL,       // __builtin_ffsl / __builtin_ffsll
    TK_BUILTIN_OBJ_SIZE,    // __builtin_object_size / __builtin_dynamic_object_size
    TK_BUILTIN_RET_ADDR,    // __builtin_return_address
    TK_BUILTIN_FRAME_ADDR,  // __builtin_frame_address
    TK_BUILTIN_MEMCPY,      // __builtin_memcpy
    TK_BUILTIN_MEMSET,      // __builtin_memset
    TK_BUILTIN_MEMMOVE,     // __builtin_memmove
    TK_BUILTIN_MEMCMP,      // __builtin_memcmp
    TK_BUILTIN_STRLEN,      // __builtin_strlen
    TK_BUILTIN_ADD_OVF,     // __builtin_add_overflow
    TK_BUILTIN_SUB_OVF,     // __builtin_sub_overflow
    TK_BUILTIN_MUL_OVF,     // __builtin_mul_overflow
    TK_BUILTIN_ALLOCA,      // __builtin_alloca / __builtin_alloca_uninitialized
    TK_INT128,         // __int128
    TK_FLOAT32,        // _Float32
    TK_FLOAT64,        // _Float64
    TK_FLOAT32X,       // _Float32x
    TK_FLOAT64X,       // _Float64x

    // Punctuators & Operators
    TK_LPAREN,      // (
    TK_RPAREN,      // )
    TK_LBRACK,      // [
    TK_RBRACK,      // ]
    TK_LBRACE,      // {
    TK_RBRACE,      // }
    TK_DOT,         // .
    TK_ARROW,       // ->
    TK_INC,         // ++
    TK_DEC,         // --
    TK_AMP,         // &
    TK_STAR,        // *
    TK_PLUS,        // +
    TK_MINUS,       // -
    TK_TILDE,       // ~
    TK_BANG,        // !
    TK_SLASH,       // /
    TK_PERCENT,     // %
    TK_SHL,         // <<
    TK_SHR,         // >>
    TK_LT,          // <
    TK_GT,          // >
    TK_LE,          // <=
    TK_GE,          // >=
    TK_EQ,          // ==
    TK_NE,          // !=
    TK_CARET,       // ^
    TK_PIPE,        // |
    TK_LAND,        // &&
    TK_LOR,         // ||
    TK_QUEST,       // ?
    TK_COLON,       // :
    TK_SEMI,        // ;
    TK_ELLIPSIS,    // ...
    TK_ASSIGN,      // =
    TK_MUL_ASSIGN,  // *=
    TK_DIV_ASSIGN,  // /=
    TK_MOD_ASSIGN,  // %=
    TK_ADD_ASSIGN,  // +=
    TK_SUB_ASSIGN,  // -=
    TK_SHL_ASSIGN,  // <<=
    TK_SHR_ASSIGN,  // >>=
    TK_AND_ASSIGN,  // &=
    TK_XOR_ASSIGN,  // ^=
    TK_OR_ASSIGN,   // |=
    TK_COMMA,       // ,
    TK_HASH,        // #
    TK_HASHHASH,    // ##

    TK_COUNT
};

// Token flags
enum TokFlags : uint16_t {
    TF_NONE     = 0,
    TF_UNSIGNED = 1 << 0,
    TF_LONG     = 1 << 1,
    TF_LLONG    = 1 << 2,
    TF_FLOAT32  = 1 << 3,
    TF_LDOUBLE  = 1 << 4,
    TF_WIDE     = 1 << 5,
    TF_HEX      = 1 << 6,
};

// ============================================================
// GPU-Resident Virtual File System (VFS)
// ============================================================
struct VfsFileEntry {
    uint32_t path_off;      // offset in vfs_paths
    uint32_t path_len;
    uint32_t macro_off;     // escaped __FILE__ spelling, independent of lookup key
    uint32_t macro_len;
    uint32_t dir_off;       // parent directory offset in vfs_paths
    uint32_t dir_len;
    uint32_t data_off;      // offset in vfs_data (NUL-terminated)
    uint32_t data_len;
    uint64_t path_hash;     // hash of canonical path
    int32_t  include_dir_id;// which -I index it came from (-1 if local)
    uint32_t input_define_count; // root only, checked against its private directives
    uint64_t guard_hash;    // 0 if no simple #ifndef GUARD, else FNV-1a of GUARD macro
    uint32_t guard_off;     // offset in vfs_paths
    uint32_t guard_len;
};

struct VfsLookupSlot {
    uint64_t key_hash;      // hash of lookup key (full path or "dir_idx:rel_path")
    uint32_t key_off;       // offset in vfs_keys
    uint32_t key_len;
    int32_t  file_id;       // -1 if empty
};

struct GpuVfs {
    char*          d_data;          // all unique file contents concatenated
    uint32_t       data_size;
    bool           strict_pp;
    bool           error_date_time;
    bool           diagnostic_color;
    uint8_t        trigraph_severity;
    uint8_t        pragma_severity;
    uint8_t        undef_severity; // 0 disabled, 1 warning, 2 error
    bool           macro_end_line; // Clang-style expansion locations for ARM64 kernel builds
    bool           input_defs_late; // Safe to install private defines after shared template/PCH
    char*          d_paths;         // all file paths
    uint32_t       paths_size;
    VfsFileEntry*  d_files;
    uint32_t       num_files;

    // Open-addressing hash table mapping canonical path -> file_id
    VfsLookupSlot* d_hash;
    char*          d_keys;
    uint32_t       hash_cap;        // power of 2

    // Search paths (in priority order: -I dirs, builtin include/, /usr/include/x86_64-linux-gnu, /usr/include)
    uint32_t*      d_inc_off;
    uint32_t*      d_inc_len;
    uint32_t       num_inc_dirs;

    // CLI -D predefined macros buffer (already formatted as "#define NAME VAL\n")
    char*          d_predefs;
    uint32_t       predefs_len;

    // CLI -include forced header file IDs (processed before every TU)
    int32_t        force_inc_fids[8];
    uint32_t       num_force_inc;
    uint32_t       input_defs_base; // 0 or first private file, indexed by root file ID
};

// ============================================================
// Translation Unit (TU) Descriptor & SoA Token Stream
// ============================================================
struct TuDesc {
    uint32_t tu_id;
    int32_t  vfs_file_id;
    uint32_t pp_off;        // offset in d_pp_buf
    uint32_t pp_len;        // preprocessed byte length
    uint32_t tok_start;     // start index in global SoA token arrays
    uint32_t tok_count;     // number of tokens in this TU (including trailing TK_EOF)
    uint32_t func_start;    // start index in global function job list
    uint32_t func_count;    // number of defined functions in this TU
    int32_t  error_code;    // 0 if ok
    uint32_t error_line;
    char     error_msg[128];
};

struct PpChunk {
    uint32_t tu_id;
    int32_t  file_id;
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t epoch;
    uint32_t flags;       // ChunkFlags
    uint32_t dir_id;      // VfsDirEntry index for d_dir_cache, or UINT32_MAX if uncacheable
};

struct TokenStreamSoA {
    // Borrowed from the current preprocessing wave, through backend emission.
    const PpChunk* pp_chunks;
    const uint32_t* pp_offsets;
    uint32_t pp_count;
    char*     d_src;        // contiguous preprocessed source buffer for all TUs
    uint32_t  src_size;
    uint32_t  src_cap;
    uint8_t*  d_kind;       // [total_tokens]
    uint32_t* d_off;        // [total_tokens] byte offset in d_src
    uint32_t* d_len;        // [total_tokens] byte length
    uint64_t* d_val;        // [total_tokens] hash / int val / double bits
    uint16_t* d_flags;      // [total_tokens]
    uint32_t* d_match;      // [total_tokens] matching brace/paren/bracket index (UINT32_MAX if none)
    int32_t*  d_depth;      // [total_tokens] brace depth
    uint32_t* d_line;       // [total_tokens] line number within TU
    uint32_t  total_tokens;
    uint32_t  cap_tokens;
};

// ============================================================
// Function Compilation Job (Phase 3 -> Phase 4/5)
// ============================================================
struct A64FrameInfo {
    int32_t save_base;   // FP-relative offset of first callee save
    uint32_t leave_pc;   // instruction index after callee restores
    uint8_t save_pc[5];  // instruction index after saving x19 through x23
    uint8_t pac;
    uint8_t frameless;
};

// Diagnostics with independent warning and error severity. Keep these
// separate from target flags, including the encoded stack guard offset.
enum A64Warning : uint64_t {
    AW_PROTOTYPE = 1u << 0,
    AW_DECLARATION = 1u << 1,
    AW_FALLTHROUGH = 1u << 2,
    AW_FORMAT = 1u << 3,
    AW_FORMAT_SECURITY = 1u << 4,
    AW_FRAME = 1u << 5,
    AW_INCLUDE_DIR = 1u << 6,
    AW_UNDEF = 1u << 7,
    AW_INDENT = 1u << 8,
    AW_OLD_STYLE = 1u << 9,
    AW_UNUSED_FUNCTION = 1u << 10,
    AW_CAST_FUNCTION = 1u << 11,
    AW_ENUM_CONVERSION = 1u << 12,
    AW_POINTER_SIGN = 1u << 13,
    AW_UNUSED_VARIABLE = 1u << 14,
    AW_UNUSED_SET = 1u << 15,
    AW_UNUSED_PARAM = 1u << 16,
    AW_MISSING_FIELDS = 1u << 17,
    AW_SIGN_COMPARE = 1u << 18,
    AW_PTR_ENUM = 1u << 19,
    AW_UNKNOWN_PRAGMA = 1u << 20,
    AW_INVALID_PCH = 1u << 21,
    AW_TRUNCATION = 1u << 22,
    AW_OVERFLOW = 1u << 23,
    AW_NONNULL = 1u << 24,
    AW_MAYBE_UNINIT = 1u << 25,
    AW_OVERRIDE = 1u << 26,
    AW_C2X = 1u << 27,
    AW_LIMITS = 1u << 28,
    AW_RANGE = 1u << 29,
    AW_NEG_SHIFT = 1u << 30,
    AW_UNTERM = 1u << 31,
    AW_ENUM_BINARY = 1ull << 32,
    AW_ENUM_TERNARY = 1ull << 33,
    AW_FRAME_ADDR = 1ull << 34,
    AW_PACKED_ADDR = 1ull << 35,
    AW_CONST_INIT = 1ull << 36,
    AW_GNU = 1ull << 37,
    AW_PTR_TRUNC = 1ull << 38,
    AW_PTR_OVER = 1ull << 39,
    AW_FMT_ATTR = 1ull << 40,
    AW_UNUSED_CONST = 1ull << 41,
    AW_MS_ANON = 1ull << 42,
    AW_UNALIGNED = 1ull << 43,
    AW_TRIGRAPHS = 1ull << 44,
    AW_PSABI = 1ull << 45,
    AW_THREAD = 1ull << 46,
    AW_THREAD_POINTER = 1ull << 47,
    AW_THREAD_BETA = 1ull << 48,
    AW_STRICT_PROTO = 1ull << 49,
    AW_EMPTY_BODY = 1ull << 50,
    AW_IGNORED_QUAL = 1ull << 51,
    AW_VLA = 1ull << 52,
    AW_POINTER_ARITH = 1ull << 53,
    AW_DECL_AFTER = 1ull << 54,
    AW_INIT_SELF = 1ull << 55,
    AW_LOGICAL_OP = 1ull << 56,
    AW_SHIFT_OVERFLOW = 1ull << 57,
    AW_SET_PARAM = 1ull << 58,
    AW_WRITE_STRINGS = 1ull << 59,
    AW_PACKED_ALIGN = 1ull << 60,
    AW_ABSOLUTE = 1ull << 61,
    AW_MS_ENUM = 1ull << 62,
    AW_FORMAT_NONLITERAL = 1ull << 63,
};

struct A64Warnings {
    uint64_t enabled, errors;
    uint32_t frame_limit;
    bool color, show_inlining, shift_level_two, check_header_constants, format_level_two;
};

inline const char* a64_severity(bool error, bool color) {
    if (!color) return error ? "error" : "warning";
    return error ? "\033[1;31merror\033[0m" : "\033[1;35mwarning\033[0m";
}

// Only the first parser error has a diagnostic. Capture its actual
// inline stack as the parser unwinds, including nested asm helpers.
struct A64InlineTrace {
    uint16_t symbols[8]; // at most 65536 symbols per TU
    uint8_t depth;
};

struct FuncJob {
    uint32_t tu_id;
    uint32_t sym_id;        // symbol index in TU's symbol table
    uint32_t type_id;       // function TypeId in TU's type pool
    uint32_t body_start;    // global token index of '{'
    uint32_t body_end;      // global token index of matching '}'
    uint32_t tok_len;       // body_end - body_start + 1 (used for length-sorted scheduling!)
    uint32_t code_off;      // byte offset in function code arena
    uint32_t code_len;      // generated x86-64 machine code bytes
    uint32_t reloc_off;     // start index in reloc arena
    uint32_t reloc_count;   // number of relocations emitted
    uint32_t text_sec_off;  // final offset inside TU's .text section (after prefix sum)
    int32_t  error_code;
    uint32_t func_flags;    // bit 0: static inline candidate for dead-function elimination
    A64FrameInfo frame;
    uint64_t warnings;
    uint32_t frame_bytes;
    A64InlineTrace inline_trace;
    uint32_t debug_file, debug_line;
    uint32_t jump_head;    // first lowered static-key site
    uint32_t bug_head;     // first lowered arm64 BUG site, one-based byte offset
};

// ============================================================
// Per-Stage Timing Profile
// ============================================================
struct CompileProfile {
    double host_vfs_ms;
    double h2d_ms;
    double gpu_preprocess_ms;
    double gpu_lex_dfa_ms;
    double gpu_lex_tok_ms;
    double gpu_struct_idx_ms;
    double gpu_decl_pass_ms;
    double gpu_func_sort_ms;
    double gpu_func_parse_ir_ms;   // Arch D stage 1 (or Arch C combined codegen)
    double gpu_ir_opt_regalloc_ms; // Arch D stage 2
    double gpu_x86_lower_ms;       // Arch D stage 3
    double gpu_elf_build_ms;
    double d2h_ms;
    double host_write_ms;
    double total_wall_ms;
    uint32_t total_tus;
    uint32_t total_funcs;
    uint32_t total_tokens;
    uint64_t total_pp_bytes;
    uint64_t total_code_bytes;
};

// ============================================================
// Shared 9-State Lexical DFA Monoid (used by Preprocessor & Lexer)
// ============================================================
enum LexDfaState : uint8_t {
    S_CODE  = 0,
    S_LCOM  = 1,
    S_BCOM  = 2,
    S_STR   = 3,
    S_STR_E = 4,
    S_CHR   = 5,
    S_CHR_E = 6,
    S_SLASH = 7,
    S_BSTAR = 8
};

static constexpr uint64_t DFA_IDENTITY = 0x0876543210ULL;

__device__ __forceinline__ uint64_t dfa_pack(
    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
    uint64_t s4, uint64_t s5, uint64_t s6, uint64_t s7, uint64_t s8)
{
    return (s0) | (s1<<4) | (s2<<8) | (s3<<12) | (s4<<16) | (s5<<20) | (s6<<24) | (s7<<28) | (s8<<32);
}

__device__ __forceinline__ uint64_t dfa_char_trans(unsigned char c) {
    switch (c) {
        case '/':  return dfa_pack(S_SLASH, S_LCOM, S_BCOM, S_STR, S_STR, S_CHR, S_CHR, S_LCOM, S_CODE);
        case '*':  return dfa_pack(S_CODE,  S_LCOM, S_BSTAR, S_STR, S_STR, S_CHR, S_CHR, S_BCOM, S_BSTAR);
        case '"':  return dfa_pack(S_STR,   S_LCOM, S_BCOM, S_CODE, S_STR, S_CHR, S_CHR, S_STR,  S_BCOM);
        case '\'': return dfa_pack(S_CHR,   S_LCOM, S_BCOM, S_STR,  S_STR, S_CODE, S_CHR, S_CHR, S_BCOM);
        case '\\': return dfa_pack(S_CODE,  S_LCOM, S_BCOM, S_STR_E, S_STR, S_CHR_E, S_CHR, S_CODE, S_BCOM);
        case '\n': return dfa_pack(S_CODE,  S_CODE, S_BCOM, S_CODE, S_STR, S_CODE, S_CHR, S_CODE, S_BCOM);
        case '\0': return dfa_pack(S_CODE,  S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE);
        default:   return dfa_pack(S_CODE,  S_LCOM, S_BCOM, S_STR,  S_STR, S_CHR,  S_CHR, S_CODE, S_BCOM);
    }
}

struct DfaComposeOp {
    __device__ __forceinline__ uint64_t operator()(const uint64_t& f, const uint64_t& g) const {
        uint64_t r = 0;
        #pragma unroll
        for (int s = 0; s < 9; s++) {
            uint32_t mid = (uint32_t)((f >> (s * 4)) & 0xFULL);
            uint64_t dst = (g >> (mid * 4)) & 0xFULL;
            r |= (dst << (s * 4));
        }
        return r;
    }
};

__device__ __forceinline__ uint8_t dfa_apply(uint64_t f, uint8_t st) {
    return (uint8_t)((f >> (st * 4)) & 0xFULL);
}
