#include "arm64_cxx_dirs.hpp"
#include "compiler_api.hpp"
#include "host_vfs.hpp"
#include "rust_cfg.hpp"
#include "gpu_a64_data_asm.cuh"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <unordered_map>
#include <thread>
#include <atomic>
#include <mutex>
#include <fcntl.h>
#include <fnmatch.h>
#include <unistd.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <errno.h>

static std::string resolve_builtin_inc() {
    if (const char* env_inc = getenv("GPUCC_INCLUDE_DIR")) {
        if (env_inc[0] && std::filesystem::is_directory(env_inc)) return env_inc;
    }
    char exe[4096];
    ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = '\0';
        std::filesystem::path dir = std::filesystem::path(exe).parent_path();
        std::error_code ec;
        if (std::filesystem::is_directory(dir / ".." / "include", ec)) {
            return std::filesystem::weakly_canonical(dir / ".." / "include", ec).string();
        }
        if (std::filesystem::is_directory(dir / "include", ec)) {
            return (dir / "include").string();
        }
    }
    return "include";
}

struct WarningRule {
    uint64_t bits;
    std::string pattern;
    bool emit;
};

struct CliOpts {
    std::vector<WarningRule> warning_rules;
    std::vector<std::string> inputs;
    std::vector<std::string> link_inputs;
    std::vector<std::string> link_flags;
    std::vector<std::string> inc_dirs;
    std::vector<std::string> defines;
    InputDefines input_defines;
    std::vector<std::string> force_includes;
    std::vector<std::string> macro_maps;
    std::vector<std::string> system_dirs, dep_targets;
    std::string dep_file;
    bool deps = false, dep_system = false, dep_phony = false;
    std::string out_file;
    std::string out_dir;
    std::string emit_archive;
    std::string builtin_inc = resolve_builtin_inc();
    GpuArchMode arch = ARCH_D_IR_PIPELINE;
    uint32_t batch_size = 96;
    bool batch_size_explicit = false;
    bool profile = false;
    bool compile_only = false;
    bool preprocess_only = false;
    bool data_asm = false;
    A64LayoutOptions layout;
    A64Warnings warnings{};
    bool nostdinc = false;
    bool nostdincxx = false;
    bool is_c11 = false;
    bool cxx = false;
    bool rust = false;
    std::vector<uint32_t> rust_cfg;
    bool show_help = false;
    uint64_t compile_flags = CF_NONE;
};

static inline std::string fast_stem(const std::string& p) {
    size_t slash = p.find_last_of('/');
    size_t start = (slash == std::string::npos) ? 0 : (slash + 1);
    size_t dot = p.find_last_of('.');
    if (dot != std::string::npos && dot > start) {
        return p.substr(start, dot - start);
    }
    return p.substr(start);
}

static inline void make_obj_names(
    const std::string& src, const std::string& out_dir,
    uint32_t idx, bool has_dup_stem,
    std::string& out_full, std::string& out_rel)
{
    std::string stem = fast_stem(src);
    if (has_dup_stem) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%04u_", idx);
        out_rel = std::string(buf) + stem + ".o";
    } else {
        out_rel = stem + ".o";
    }
    if (!out_dir.empty()) {
        out_full.reserve(out_dir.size() + 1 + out_rel.size());
        out_full = out_dir;
        if (out_full.back() != '/') out_full.push_back('/');
        out_full.append(out_rel);
    } else {
        size_t slash = src.find_last_of('/');
        size_t dot = src.find_last_of('.');
        if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
            out_full = src.substr(0, dot) + ".o";
        } else {
            out_full = src + ".o";
        }
    }
}

static void print_usage(FILE* fp) {
    fprintf(fp,
        "Usage: gpucc [options] file1.c [file2.c ...] [@filelist.txt]\n"
        "\n"
        "Common options:\n"
        "  -o <file>              Output executable (or object file with -c)\n"
        "  -E -P                  Preprocess one input without line markers\n"
        "  -c                     Compile to .o object file(s) without linking\n"
        "  --outdir <dir>         Write compiled .o files into <dir>\n"
        "  --emit-archive <a.a>   Write compiled objects directly to a GNU ar archive\n"
        "  -I<dir>, -isystem <d>  Add header search path\n"
        "  -D<name[=val]>         Define preprocessor macro\n"
        "  --input-define=N:NAME[=VALUE]  Define an object macro for ARM64 Linux C input N (zero-based)\n"
        "  -include <header>      Force-include header before compilation\n"
        "  -l<lib>, -L<dir>       Pass library / search path to linker\n"
        "  --profile              Print per-stage GPU pipeline timings\n"
        "  -h, --help             Show this help message\n"
        "\n"
        "Advanced & daemon options:\n"
        "  --target=aarch64-linux-gnu  Experimental ARM64 output (Arch D)\n"
        "  --cfg KEY[=\"VALUE\"]   Rust configuration (also @file of --cfg=... lines)\n"
        "  -x c|c++|rust|none      Input language (ARM64 C++17 or no_std Rust subset, one input)\n"
        "  --target=aarch64-w64-mingw32  Experimental ARM64 COFF (-c, one small C input)\n"
        "  --elf-layout=llvm|gnu  Experimental AArch64 ELF layout for small objects\n"
        "  --elf-ident=<text>     Set .comment in an explicit ELF layout (default gpucc)\n"
        "  --arch=A|B|C|D         Select GPU backend architecture (default: D)\n"
        "  --batch-size <N>       Max translation units per GPU wave (default: 96)\n"
        "  --daemon               Run persistent GPU compiler daemon\n"
        "  --client               Compile via resident daemon (or set GPUCC_DAEMON=1)\n"
        "  --daemon-stop          Stop running daemon\n"
        "  --daemon-pid=<pid>     Require this running daemon for --client or --daemon-stop\n"
        "  --daemon-sock <path>   Custom Unix socket path for daemon\n"
    );
}

static bool has_suffix(const std::string& s, const char* suf) {
    size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

// Make's parser treats whitespace, # and $ specially in file names.
static std::string make_quote(const std::string& path) {
    std::string result;
    size_t backslashes = 0;
    for (char c : path) {
        if (c == ' ' || c == '\t') result.append(backslashes + 1, '\\');
        else if (c == '#') result += '\\';
        else if (c == '$') result += '$';
        result += c;
        backslashes = c == '\\' ? backslashes + 1 : 0;
    }
    return result;
}

// Linux context-analysis mappings use ordered source globs. Reject
// unknown sections and directives instead of suppressing unrelated checks.
static bool load_warning_rules(const std::string& name, std::vector<WarningRule>& rules) {
    std::ifstream file(name);
    if (!file) {
        fprintf(stderr,"gpucc: cannot open warning suppression mappings '%s'\n",name.c_str());
        return false;
    }
    uint64_t bits=0;
    unsigned number=0;
    std::string line;
    while (std::getline(file,line)) {
        ++number;
        auto start=line.find_first_not_of(" \t\r");
        if (start==std::string::npos || line[start]=='#') continue;
        line=line.substr(start,line.find_last_not_of(" \t\r")-start+1);
        if (line=="[thread-safety]") bits=AW_THREAD | AW_THREAD_POINTER | AW_THREAD_BETA;
        else if (line=="[thread-safety-pointer]") bits=AW_THREAD_POINTER;
        else if (line=="[thread-safety-beta]") bits=AW_THREAD_BETA;
        else {
            bool emit=has_suffix(line,"=emit");
            if (emit) line.resize(line.size()-5);
            if (!bits || line.rfind("src:",0)!=0 || line.size()<=4 ||
                line.find_first_of("=\\[]?")!=std::string::npos) {
                fprintf(stderr,"gpucc: unsupported warning suppression mapping at %s:%u\n",name.c_str(),number);
                return false;
            }
            rules.push_back({bits,line.substr(4),emit});
        }
    }
    if (file.bad()) {
        fprintf(stderr,"gpucc: cannot read warning suppression mappings '%s'\n",name.c_str());
        return false;
    }
    return true;
}

static std::vector<uint64_t> suppressed_warnings(const GpuVfs& vfs, const std::vector<WarningRule>& rules) {
    if (rules.empty()) return {};
    std::vector<VfsFileEntry> files(vfs.num_files);
    std::string paths(vfs.paths_size,'\0');
    CUDA_CHECK(cudaMemcpy(files.data(),vfs.d_files,files.size()*sizeof(VfsFileEntry),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(paths.data(),vfs.d_paths,paths.size(),cudaMemcpyDeviceToHost));
    std::vector<uint64_t> result(files.size());
    for (unsigned i=0; i<files.size(); ++i) {
        std::string path=paths.substr(files[i].path_off,files[i].path_len);
        for (const auto& rule : rules) {
            if (fnmatch(rule.pattern.c_str(),path.c_str(),0)!=0) continue;
            if (rule.emit) result[i]&=~rule.bits;
            else result[i]|=rule.bits;
        }
    }
    return result;
}

// GCC looks beside included headers for a compiled .gch file. gpucc
// cannot consume a foreign PCH. Check only files the preprocessor entered.
static bool check_a64_pch(const CliOpts& opt, const GpuVfs& vfs, const std::vector<uint32_t>& bits,
                          const std::vector<TuDesc>& tus) {
    std::vector<VfsFileEntry> files(vfs.num_files);
    std::string names(vfs.paths_size, '\0');
    CUDA_CHECK(cudaMemcpy(files.data(), vfs.d_files, files.size()*sizeof(VfsFileEntry), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(names.data(), vfs.d_paths, names.size(), cudaMemcpyDeviceToHost));
    const size_t stride = bits.size()/tus.size();
    bool error = opt.warnings.errors & AW_INVALID_PCH;
    for (unsigned i=0; i<files.size(); ++i) {
        for (size_t t=0; t<tus.size(); ++t) {
            if (i==tus[t].vfs_file_id || !(bits[t*stride+i/32] & (1u<<(i%32)))) continue;
            std::string pch = names.substr(files[i].path_off,files[i].path_len) + ".gch";
            if (access(pch.c_str(),R_OK)==0) {
                fprintf(stderr,"gpucc: AArch64: %s: cannot use precompiled header '%s' [-W%sinvalid-pch]\n",
                        a64_severity(error,opt.warnings.color),pch.c_str(),error ? "error=" : "");
                if (error) return false;
            }
            break;
        }
    }
    return true;
}

static bool write_deps(const CliOpts& opt, const GpuVfs& vfs, const std::vector<uint32_t>& bits,
                       const std::vector<TuDesc>& tus, const std::vector<uint32_t>& order,
                       const std::vector<std::string>& outputs, unsigned start,
                       const std::vector<std::string>& blobs = {}) {
    namespace fs = std::filesystem;
    std::vector<VfsFileEntry> files(vfs.num_files);
    std::string names(vfs.paths_size, '\0');
    CUDA_CHECK(cudaMemcpy(files.data(), vfs.d_files, files.size()*sizeof(VfsFileEntry), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(names.data(), vfs.d_paths, names.size(), cudaMemcpyDeviceToHost));
    auto system_dirs = opt.system_dirs;
    if (!opt.nostdinc) {
        system_dirs.push_back(opt.builtin_inc);
        if (opt.compile_flags & CF_AARCH64) arm64_system_dirs(system_dirs);
        else system_dirs.push_back("/usr/include");
    }
    for (auto& dir : system_dirs) {
        dir = fs::absolute(dir).lexically_normal().string();
        if (dir.back() != '/') dir += '/';
    }
    const size_t stride = bits.size()/tus.size();
    for (size_t t=0; t<tus.size(); ++t) {
        const auto& obj = outputs[start+t];
        std::string path = opt.dep_file.empty() ? fs::path(obj).replace_extension(".d").string() : opt.dep_file;
        std::string line, phony;
        for (const auto& target : opt.dep_targets) {
            if (!line.empty()) line += ' ';
            line += target;
        }
        if (line.empty()) line = make_quote(obj);
        line += ": " + make_quote(opt.inputs[order[start+t]]);
        for (unsigned i=0; i<files.size(); ++i) {
            if (i == tus[t].vfs_file_id || !(bits[t*stride + i/32] & (1u << (i%32)))) continue;
            std::string name = names.substr(files[i].path_off,files[i].path_len);
            if (!opt.dep_system && std::any_of(system_dirs.begin(),system_dirs.end(),
                [&](const auto& dir) { return name.rfind(dir,0) == 0; })) continue;
            std::string quoted = make_quote(name);
            line += " " + quoted;
            if (opt.dep_phony) phony += quoted + ":\n";
        }
        for (const auto& blob : blobs) {
            std::string quoted=make_quote(blob);
            line += " " + quoted;
            if (opt.dep_phony) phony += quoted + ":\n";
        }
        std::ofstream file(path);
        file << line << '\n' << phony;
        file.close();
        if (!file) {
            fprintf(stderr,"gpucc: could not write dependencies to '%s'\n",path.c_str());
            return false;
        }
    }
    return true;
}

// A positive option enables a warning without cancelling explicit
// promotion. -Wno-error= only changes severity and never enables a check.
struct WarningSelection {
    uint64_t enabled = 0, errors = 0;
};

static bool parse_a64_warning(const std::string& arg, A64Warnings& opts,
                              WarningSelection& named, WarningSelection& subgroup) {
    if (arg.rfind("-W",0)!=0) return false;
    bool promote = arg.rfind("-Werror=",0)==0;
    bool demote = arg.rfind("-Wno-error=",0)==0;
    bool disable = !demote && arg.rfind("-Wno-",0)==0;
    std::string name = arg.substr(promote ? 8 : demote ? 11 : disable ? 5 : 2);
    static constexpr struct { const char* name; uint64_t bit; } checks[] = {
        {"missing-prototypes", AW_PROTOTYPE}, {"missing-declarations", AW_DECLARATION},
        {"implicit-fallthrough", AW_FALLTHROUGH}, {"format", AW_FORMAT},
        {"format-nonliteral", AW_FORMAT_NONLITERAL},
        {"format-security", AW_FORMAT_SECURITY}, {"missing-include-dirs", AW_INCLUDE_DIR},
        {"undef", AW_UNDEF}, {"misleading-indentation", AW_INDENT},
        {"old-style-definition", AW_OLD_STYLE}, {"unused-function", AW_UNUSED_FUNCTION},
        {"cast-function-type", AW_CAST_FUNCTION}, {"enum-conversion", AW_ENUM_CONVERSION},
        {"pointer-sign", AW_POINTER_SIGN}, {"unused-variable", AW_UNUSED_VARIABLE},
        {"unused-but-set-variable", AW_UNUSED_SET}, {"unused-parameter", AW_UNUSED_PARAM},
        {"missing-field-initializers", AW_MISSING_FIELDS}, {"sign-compare", AW_SIGN_COMPARE},
        {"pointer-to-enum-cast", AW_PTR_ENUM}, {"unknown-pragmas", AW_UNKNOWN_PRAGMA},
        {"invalid-pch", AW_INVALID_PCH},
        {"format-truncation", AW_TRUNCATION},
        {"format-overflow", AW_OVERFLOW},
        {"nonnull-compare", AW_NONNULL},
        {"maybe-uninitialized", AW_MAYBE_UNINIT},
        {"override-init", AW_OVERRIDE},
        {"c2x-extensions", AW_C2X},
        {"type-limits", AW_LIMITS},
        {"tautological-constant-out-of-range-compare", AW_RANGE},
        {"shift-negative-value", AW_NEG_SHIFT},
        {"enum-enum-conversion", AW_ENUM_BINARY},
        {"enum-compare-conditional", AW_ENUM_TERNARY},
        {"frame-address", AW_FRAME_ADDR},
        {"address-of-packed-member", AW_PACKED_ADDR},
        {"default-const-init-unsafe", AW_CONST_INIT},
        {"gnu", AW_GNU},
        {"format-truncation-non-kprintf", AW_PTR_TRUNC},
        {"format-overflow-non-kprintf", AW_PTR_OVER},
        {"missing-format-attribute", AW_FMT_ATTR},
        {"unused-const-variable", AW_UNUSED_CONST},
        {"microsoft-anon-tag", AW_MS_ANON},
        {"unaligned-access", AW_UNALIGNED},
        {"trigraphs", AW_TRIGRAPHS},
        {"psabi", AW_PSABI},
        {"strict-prototypes", AW_STRICT_PROTO},
        {"empty-body", AW_EMPTY_BODY},
        {"ignored-qualifiers", AW_IGNORED_QUAL},
        {"vla", AW_VLA},
        {"pointer-arith", AW_POINTER_ARITH},
        {"declaration-after-statement", AW_DECL_AFTER},
        {"init-self", AW_INIT_SELF},
        {"logical-op", AW_LOGICAL_OP},
        {"shift-overflow", AW_SHIFT_OVERFLOW},
        {"unused-but-set-parameter", AW_SET_PARAM},
        {"write-strings", AW_WRITE_STRINGS},
        {"packed-not-aligned", AW_PACKED_ALIGN},
        {"absolute-value", AW_ABSOLUTE},
        {"microsoft-enum-forward-reference", AW_MS_ENUM},
        {"thread-safety", AW_THREAD},
        {"thread-safety-pointer", AW_THREAD_POINTER},
        {"thread-safety-beta", AW_THREAD_BETA},
        {"unterminated-string-initialization", AW_UNTERM}
    };
    // GCC's -Wall checks constants in the primary file. A specific
    // -Wunused-const-variable also includes headers.
    if (!demote && !disable && (name=="unused-const-variable" ||
        name=="unused-const-variable=1" || name=="unused-const-variable=2")) {
        opts.check_header_constants = name!="unused-const-variable=1";
        name="unused-const-variable";
    }
    if (!demote && !disable && (name=="shift-overflow" || name=="shift-overflow=1" ||
                                name=="shift-overflow=2")) {
        opts.shift_level_two = name=="shift-overflow=2";
        name="shift-overflow";
    }
    uint64_t bit=0;
    for (const auto& check : checks)
        if (name==check.name) bit=check.bit;
    if (name.rfind("frame-larger-than=",0)==0 && !demote && !disable) {
        const char* digits=name.c_str()+sizeof("frame-larger-than=")-1;
        if (!*digits) return false;
        unsigned limit=0;
        for (; *digits; ++digits) {
            if (*digits<'0' || *digits>'9') return false;
            unsigned d=*digits-'0';
            if (limit>(UINT32_MAX-d)/10) return false;
            limit=limit*10+d;
        }
        opts.frame_limit=limit;
        bit=AW_FRAME;
    } else if (name=="frame-larger-than" && (disable || demote)) bit=AW_FRAME;
    // Explicit checks outrank subgroups, which outrank broad groups.
    // Keep severity separate so a demotion never enables a check.
    constexpr uint64_t unused = AW_UNUSED_FUNCTION | AW_UNUSED_VARIABLE | AW_UNUSED_SET | AW_UNUSED_CONST;
    WarningSelection blocked{};
    if (!disable && !demote && (name=="format=1" || name=="format=2")) {
        // A specific -Wno-format-nonliteral must preserve the separate
        // security check, regardless of its position relative to level 2.
        opts.format_level_two = name=="format=2";
        bit = AW_FORMAT;
        uint64_t extra = AW_FORMAT_NONLITERAL | AW_FORMAT_SECURITY;
        if (opts.format_level_two) bit |= extra;
        else opts.enabled &= ~(extra & ~named.enabled);
        blocked.enabled = named.enabled & extra;
        blocked.errors = named.errors & extra;
        subgroup.enabled |= bit;
        if (promote) subgroup.errors |= bit;
    } else if (name=="all" || name=="extra" || name=="unused" || bit==AW_TRUNCATION || bit==AW_OVERFLOW ||
        bit==AW_ENUM_CONVERSION) {
        blocked = named;
        if (name!="all" && name!="extra") {
            if (name=="unused") bit = unused;
            else if (bit==AW_TRUNCATION) bit |= AW_PTR_TRUNC;
            else if (bit==AW_OVERFLOW) bit |= AW_PTR_OVER;
            else bit |= AW_ENUM_BINARY | AW_ENUM_TERNARY;
            if (!demote) subgroup.enabled |= bit;
            if (promote || demote || disable) subgroup.errors |= bit;
        } else {
            blocked.enabled |= subgroup.enabled;
            blocked.errors |= subgroup.errors;
            bit = name=="all" ? unused | AW_INDENT | AW_FORMAT | AW_POINTER_SIGN | AW_UNKNOWN_PRAGMA |
                                AW_TRUNCATION | AW_OVERFLOW | AW_PTR_TRUNC | AW_PTR_OVER |
                                AW_NONNULL | AW_MAYBE_UNINIT | AW_FRAME_ADDR
                              : AW_SIGN_COMPARE | AW_MISSING_FIELDS | AW_UNUSED_PARAM |
                                AW_ENUM_CONVERSION | AW_ENUM_BINARY | AW_ENUM_TERNARY |
                                AW_CAST_FUNCTION | AW_FALLTHROUGH | AW_OVERRIDE |
                                AW_LIMITS | AW_NEG_SHIFT;
        }
    } else {
        if (!bit) return false;
        if (!demote) named.enabled |= bit;
        if (promote || demote || disable) named.errors |= bit;
    }
    if (disable) opts.enabled &= ~(bit & ~blocked.enabled);
    else if (!demote) opts.enabled |= bit & ~blocked.enabled;
    if (promote) opts.errors |= bit & ~blocked.errors;
    else if (demote || disable) opts.errors &= ~(bit & ~blocked.errors);
    return true;
}

static bool parse_cli_opts(int argc, char** argv, CliOpts& opt) {
    PendingInputDefines pending_defines;
    gpu_rust::CfgOptions rust_cfg;
    bool char_set = false, unsupported_blanket_error = false;
    bool freestanding = false, no_trapping_math = false, no_builtin = false;
    bool optimize_size = false, no_markers = false, explicit_addrsig = false;
    std::string pic_mode;
    std::string unsupported_arm, unsupported_coff, unsupported_rust;
    bool windows = false, mingw = false;
    unsigned targets = 0;
    bool lto = false, fat_lto = false, unwind_explicit = false;
    uint64_t error_flags = 0;
    WarningSelection named_warnings, warning_subgroups;
    // These diagnostics apply to the final invocation, including options
    // that precede the target or a later -Wno-error override.
    constexpr uint64_t unknown_warning=1ull<<63, unused_argument=1ull<<62,
                       ignored_option=1ull<<61, ignored_optimization=1ull<<60;
    constexpr uint64_t driver_errors=unknown_warning | unused_argument | ignored_option | ignored_optimization;
    std::string unknown_warn, unused_arg, ignored_opt, ignored_optimize;
    bool tune_x3 = false, dwarf = false;
    std::string language = "none";
    bool cxx_std = false, lifetime_dse = false;
    auto add_input = [&](const std::string& path) {
        opt.inputs.push_back(path);
        if (language == "rust" || has_suffix(path, ".rs")) {
            opt.rust = true;
            if (language != "none" && language != "rust") unsupported_rust = "-x " + language;
        } else if (language == "c++" || (language == "none" &&
            (has_suffix(path, ".cc") || has_suffix(path, ".cpp") ||
             has_suffix(path, ".cxx") || has_suffix(path, ".C"))))
            opt.cxx = true;
        else if (language == "none" && has_suffix(path, ".S")) opt.data_asm = true;
        else if (language == "none" && has_suffix(path, ".s")) unsupported_arm = path;
    };
    bool stack_strong = false, sysreg = false, sp_el0 = false;
    long guard_offset = -1;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-fsigned-char" || a == "-funsigned-char") char_set = true;
        if (a == "--target" || a == "-target" || a.rfind("--target=", 0) == 0) {
            std::string target = a.rfind("--target=", 0) == 0 ? a.substr(9) :
                                 (++i < argc ? argv[i] : "");
            ++targets;
            if (target.rfind("arm64ec", 0) == 0) {
                fprintf(stderr, "gpucc: ARM64EC is unsupported (requires a distinct ABI and relocations)\n");
                return false;
            }
            mingw = target == "aarch64-w64-mingw32" || target == "aarch64-w64-windows-gnu" ||
                    target == "aarch64-windows-gnu";
            if (mingw || target == "aarch64-windows" || target == "aarch64-windows-msvc" ||
                target == "aarch64-pc-windows-msvc" || target == "arm64-pc-windows-msvc") {
                windows = true;
                opt.compile_flags |= CF_AARCH64 | CF_A64_COFF | CF_SHORT_WCHAR;
            } else if (target == "aarch64-linux-gnu" || target == "aarch64" || target == "arm64")
                opt.compile_flags |= CF_AARCH64;
            else if (target == "x86_64-linux-gnu" || target == "x86_64")
                opt.compile_flags &= ~CF_AARCH64;
            else {
                fprintf(stderr, "gpucc: unsupported target '%s'\n", target.c_str());
                return false;
            }
            continue;
        }
        // Record before consuming arguments, including options preceding --target.
        // The Linux driver accepts some options as no-ops. COFF must opt in.
        if (unsupported_coff.empty() && !a.empty() && (a[0]=='-' || a[0]=='@') &&
            a!="-c" && a!="-o" && a!="--arch=D" && a!="--profile" && a!="-pipe" &&
            a!="-O0" && a!="-O1" && a!="-O2" && a!="-O3" && a!="-g0" &&
            a!="-ffreestanding" && a!="-fno-builtin" && a!="-fno-common" &&
            a!="-nostdinc" && a!="-fshort-wchar" && a!="-fsigned-char" &&
            a!="-std=c11" && a!="-std=c17" && a!="-std=gnu11" && a!="-std=gnu17" &&
            a!="-fno-addrsig" && a!="-march=armv8-a" && a!="-ffixed-x18" &&
            a!="--no-default-config" && a.rfind("-I",0)!=0 && a.rfind("-D",0)!=0)
            unsupported_coff = a;
        if (a == "-h" || a == "--help") { opt.show_help = true; return false; }
        if (a == "--client" || a == "--daemon" || a == "--daemon-stop" ||
            a.rfind("--daemon-pid=", 0) == 0) continue;
        if (a == "--daemon-sock" && i + 1 < argc) { i++; continue; }
        if (a == "--cfg" || a.rfind("--cfg=", 0) == 0) {
            std::string value = a == "--cfg" ? (i+1 < argc ? argv[++i] : "") : a.substr(6);
            if (!rust_cfg.add(value)) {
                fprintf(stderr, "gpucc: invalid or unsupported Rust --cfg argument\n");
                return false;
            }
            continue;
        }
        if (unsupported_rust.empty() && !a.empty() && a[0]=='-' &&
            a!="-c" && a!="-o" && a!="--arch=D" && a!="--profile" &&
            a!="-O0" && a!="-O1" && a!="-O2" && a!="-O3" &&
            a!="-x" && a!="-xrust" && a!="-xnone")
            unsupported_rust = a;
        if (a == "-c") { opt.compile_only = true; }
        else if (a == "-E") opt.preprocess_only = true;
        else if (a == "-P") no_markers = true;
        else if (a.rfind("--elf-layout=",0) == 0) {
            if (a == "--elf-layout=llvm") opt.layout.kind = 1;
            else if (a == "--elf-layout=gnu") opt.layout.kind = 2;
            else { fprintf(stderr,"gpucc: unknown ELF layout\n"); return false; }
        }
        else if (a.rfind("--elf-ident=",0) == 0) {
            std::string ident = a.substr(sizeof("--elf-ident=")-1);
            if (ident.empty() || ident.size() >= sizeof(opt.layout.ident)) {
                fprintf(stderr,"gpucc: ELF identification must contain 1 to 127 bytes\n");
                return false;
            }
            memcpy(opt.layout.ident, ident.c_str(), ident.size()+1);
        }
        else if (a == "-fno-addrsig" || a == "-faddrsig") {
            opt.layout.addrsig = explicit_addrsig = a == "-faddrsig";
        }
        else if (a == "--no-default-config") {} // gpucc has no implicit driver configuration files.
        else if (a == "-pipe") {} // Preprocessing, IR and object emission already communicate in memory.
        else if (a == "-nostdinc") { opt.nostdinc = true; }
        else if (a == "-nostdinc++") { opt.nostdincxx = true; }
        else if (a == "-o" && i + 1 < argc) { opt.out_file = argv[++i]; }
        else if (a == "--outdir" && i + 1 < argc) { opt.out_dir = argv[++i]; }
        else if (a == "--emit-archive" && i + 1 < argc) { opt.emit_archive = argv[++i]; }
        else if (a == "--batch-size" && i + 1 < argc) { opt.batch_size = (uint32_t)atoi(argv[++i]); if (opt.batch_size < 1) opt.batch_size = 1; opt.batch_size_explicit = true; }
        else if (a == "--profile") { opt.profile = true; }
        else if (a == "--arch=A" || a == "--arch=a") { opt.arch = ARCH_A_TU_THREAD; }
        else if (a == "--arch=B" || a == "--arch=b") { opt.arch = ARCH_B_TU_WARP; }
        else if (a == "--arch=C" || a == "--arch=c") { opt.arch = ARCH_C_FUNC_DIRECT; }
        else if (a == "--arch=D" || a == "--arch=d") { opt.arch = ARCH_D_IR_PIPELINE; }
        else if (a == "-I" && i + 1 < argc) { opt.inc_dirs.push_back(argv[++i]); }
        else if (a.rfind("-I", 0) == 0) { opt.inc_dirs.push_back(a.substr(2)); }
        else if (a == "-isystem" && i + 1 < argc) { opt.system_dirs.push_back(argv[++i]); }
        else if (a.rfind("-isystem",0) == 0 && a.size() > 8) opt.system_dirs.push_back(a.substr(8));
        else if (a.rfind("--input-define", 0) == 0) {
            if (a.rfind("--input-define=", 0) != 0) {
                fprintf(stderr,"gpucc: expected --input-define=N:NAME[=VALUE]\n");
                return false;
            }
            pending_defines.emplace_back(opt.defines.size(), a.substr(sizeof("--input-define=")-1));
        }
        else if (a == "-D" && i + 1 < argc) { opt.defines.push_back(argv[++i]); }
        else if (a.rfind("-D", 0) == 0) { opt.defines.push_back(a.substr(2)); }
        else if ((a == "-include" || a == "-imacros") && i + 1 < argc) { opt.force_includes.push_back(argv[++i]); }
        else if (a.rfind("-fmacro-prefix-map=", 0) == 0 || a.rfind("-ffile-prefix-map=", 0) == 0) {
            auto map = a.substr(a.find('=') + 1);
            if (map.find('=') == std::string::npos) {
                fprintf(stderr, "gpucc: expected OLD=NEW in '%s'\n", a.c_str());
                return false;
            }
            opt.macro_maps.push_back(map);
        }
        else if (a == "-ffreestanding" || a == "-fhosted") freestanding = a == "-ffreestanding";
        else if (a == "-fno-builtin" || a == "-fbuiltin") no_builtin = a == "-fno-builtin";
        else if (a == "-fno-builtin-memcpy") opt.compile_flags |= CF_NO_BUILTIN_MEMCPY;
        else if (a == "-fno-builtin-memmove") opt.compile_flags |= CF_NO_BUILTIN_MEMMOVE;
        else if (a == "-fno-builtin-memset") opt.compile_flags |= CF_NO_BUILTIN_MEMSET;
        else if (a == "-fno-math-errno") opt.compile_flags |= CF_NO_MATH_ERRNO;
        else if (a == "-fmath-errno") opt.compile_flags &= ~CF_NO_MATH_ERRNO;
        // Arch D preserves control dependencies on scalar FP operations.
        // A later maytrap option must cancel a preceding nontrapping mode.
        else if (a == "-fno-trapping-math" || a == "-ftrapping-math" ||
                 a == "-ffp-exception-behavior=maytrap")
            no_trapping_math = a == "-fno-trapping-math";
        else if (a == "-mcmodel=kernel" || a == "-fno-PIE" || a == "-fno-pie") {
            opt.compile_flags |= CF_KERNEL_MODEL;
            pic_mode.clear();
        }
        else if (a == "-mllvm") {
            // This vDSO policy requests inline memset even for large objects.
            // ARM64 already expands __builtin_memset at every size.
            if (i + 1 < argc && std::string(argv[i+1]) == "-max-store-memset=4294967294") ++i;
            else unsupported_arm = a;
        }
        else if (a == "-march=armv8-a" || a == "-march=armv8-a+crypto" ||
                 a == "-march=armv8.2-a" || a == "-march=armv8.2-a+crypto") {
            opt.compile_flags &= ~(CF_A64_CRYPTO | CF_A64_V82);
            if (a.find("+crypto") != std::string::npos) opt.compile_flags |= CF_A64_CRYPTO;
            if (a.find("v8.2") != std::string::npos) opt.compile_flags |= CF_A64_V82;
        }
        else if (a == "-mtune=cortex-x3" || a == "-mtune=generic") tune_x3 = a == "-mtune=cortex-x3";
        else if (a == "-Wa,-march=armv8.5-a") opt.compile_flags |= CF_A64_AS_V85;
        else if (a == "-Wa,-march=armv8-a") opt.compile_flags &= ~CF_A64_AS_V85;
        else if (a.rfind("-Wa,", 0) == 0 || a == "-Xassembler") unsupported_arm = a;
        else if (a == "-mstrict-align") opt.compile_flags |= CF_STRICT_ALIGN;
        else if (a == "-mno-strict-align") opt.compile_flags &= ~CF_STRICT_ALIGN;
        else if (a == "-mcmodel=tiny") opt.compile_flags |= CF_A64_TINY;
        else if (a == "-mcmodel=small") opt.compile_flags &= ~CF_A64_TINY;
        else if (a.rfind("-mcmodel=", 0) == 0) unsupported_arm = a;
        else if (a == "-g" || a == "-gdwarf-4" || a == "-g0") dwarf = a != "-g0";
        else if (a=="-fdiagnostics-color=always" || a=="-fdiagnostics-color")
            opt.warnings.color = true;
        else if (a=="-fdiagnostics-color=never" || a=="-fno-diagnostics-color")
            opt.warnings.color = false;
        else if (a=="-fdiagnostics-color=auto")
            opt.warnings.color = isatty(STDERR_FILENO) && getenv("TERM") && strcmp(getenv("TERM"),"dumb");
        else if (a=="-fdiagnostics-show-inlining-chain" || a=="-fno-diagnostics-show-inlining-chain")
            opt.warnings.show_inlining = a=="-fdiagnostics-show-inlining-chain";
        else if (a.rfind("--warning-suppression-mappings=",0)==0) {
            if (!load_warning_rules(a.substr(a.find('=')+1),opt.warning_rules)) return false;
        }
        // Virtual methods cannot occur in the supported C++ subset.
        else if (a == "-Wno-non-virtual-dtor") {}
        else if (parse_a64_warning(a,opt.warnings,named_warnings,warning_subgroups)) {}
        else if (a.rfind("-Wframe-larger-than",0)==0) unsupported_arm = a;
        else if (a == "-Wno-error") {
            // General demotion preserves more specific -Werror= options.
            unsupported_blanket_error = false;
        }
        else if (a.rfind("-Werror=",0)==0 || a.rfind("-Wno-",0)==0) {
            static constexpr struct { const char* name; uint64_t bit; } checks[] = {
                {"unknown-warning-option", unknown_warning},
                {"unused-command-line-argument", unused_argument},
                {"option-ignored", ignored_option},
                {"ignored-optimization-argument", ignored_optimization},
                {"implicit-function-declaration", CF_ERR_IMPLICIT},
                {"return-type", CF_ERR_RETURN},
                {"date-time", CF_ERR_DATE_TIME},
                {"sizeof-array-div", CF_ERR_ARRAY_DIV},
                {"implicit-int", CF_ERR_IMPLICIT_INT},
                {"int-conversion", CF_ERR_INT_CONVERSION},
                {"incompatible-pointer-types", CF_ERR_POINTER_TYPES},
            };
            bool enable = a[2]=='e';
            size_t start = enable ? 8 : a.rfind("-Wno-error=",0)==0 ? 11 : 5;
            bool found = false;
            for (const auto& check : checks) {
                if (a.compare(start, std::string::npos, check.name)) continue;
                if (enable) error_flags |= check.bit;
                else error_flags &= ~check.bit;
                found = true;
                break;
            }
            if (!found) {
                unknown_warn = a;
                if (enable) unsupported_arm = a;
            }
        }
        else if (a == "-Werror") unsupported_blanket_error = true;
        else if (a == "-fcf-protection=none") {} // ARM64 emits no CET instructions
        else if (a == "-fuse-ld=lld") opt.link_flags.push_back(a);
        else if (a == "-O0" || a == "-O1" || a == "-O2" || a == "-O3" || a == "-Os" || a == "-O") {
            opt.compile_flags &= ~(CF_A64_OPT | CF_A64_OPT3);
            if (a != "-O0") opt.compile_flags |= CF_A64_OPT;
            if (a == "-O3") opt.compile_flags |= CF_A64_OPT3;
            optimize_size = a == "-Os";
        }
        else if (a == "-mno-sse" || a == "-mno-sse2" || a == "-mgeneral-regs-only") { opt.compile_flags |= CF_NO_SSE; }
        // These options request the existing Arch D behavior. In particular
        // x18 is never allocated, all frames use x29, and aggregate brace
        // initializers zero the entire storage before writing members.
        // Integer ALU operations and constant folding both wrap at the
        // promoted width, so -fno-strict-overflow needs no separate mode.
        else if (a == "-ffixed-x18" || a == "-mlittle-endian" || a == "-fno-common" ||
                 a == "-fno-omit-frame-pointer" ||
                 a == "-fno-strict-aliasing" || a == "-fno-strict-overflow" ||
                 a == "-fno-delete-null-pointer-checks" || a == "-fno-stack-check" ||
                 a == "-fno-stack-clash-protection" ||
                 a == "-fno-builtin-wcslen" || a == "-fms-anonymous-structs" || a == "-fintegrated-as" ||
                 a == "-fzero-init-padding-bits=unions") {}
        else if (a.rfind("-fzero-init-padding-bits=", 0) == 0 ||
                 a.rfind("-ffixed-", 0) == 0) unsupported_arm = a;
        // ARM64 binds counted_by member references after the whole
        // record has been parsed, including forward count references.
        else if (a == "-fexperimental-late-parse-attributes") {}
        // Only incomplete trailing arrays are flexible in the type and
        // initializer passes. Explicit [0] and [1] have fixed extents.
        else if (a == "-fstrict-flex-arrays=3") {}
        else if (a.rfind("-fstrict-flex-arrays", 0) == 0) unsupported_arm = a;
        else if (a == "-fno-optimize-sibling-calls") opt.compile_flags |= CF_A64_NO_TAIL;
        else if (a == "-foptimize-sibling-calls") opt.compile_flags &= ~CF_A64_NO_TAIL;
        else if (a == "-fasynchronous-unwind-tables" || a == "-funwind-tables") {
            unwind_explicit = true;
            opt.compile_flags |= CF_A64_UNWIND;
        }
        else if (a == "-fno-asynchronous-unwind-tables" || a == "-fno-unwind-tables") {
            unwind_explicit = true;
            opt.compile_flags &= ~CF_A64_UNWIND;
        }
        else if (a == "-fshort-wchar") opt.compile_flags |= CF_SHORT_WCHAR;
        else if (a == "-fno-short-wchar") opt.compile_flags &= ~CF_SHORT_WCHAR;
        else if (a == "-fstack-protector-strong") stack_strong = true;
        else if (a == "-fno-stack-protector") stack_strong = false;
        else if (a == "-mstack-protector-guard=sysreg") sysreg = true;
        else if (a == "-mstack-protector-guard=global") sysreg = false;
        else if (a == "-mstack-protector-guard-reg=sp_el0") sp_el0 = true;
        else if (a.rfind("-mstack-protector-guard-offset=", 0) == 0) {
            const char* begin = a.c_str() + sizeof("-mstack-protector-guard-offset=") - 1;
            char* end;
            guard_offset = strtol(begin, &end, 0);
            if (end == begin || *end || guard_offset < 0 || guard_offset > 32760 || guard_offset % 8)
                unsupported_arm = a;
        }
        else if (a.rfind("-mstack-protector-", 0) == 0 || a.rfind("-fstack-protector", 0) == 0)
            unsupported_arm = a;
        else if (a == "-ftrivial-auto-var-init=zero") opt.compile_flags |= CF_AUTO_ZERO;
        else if (a == "-ftrivial-auto-var-init=uninitialized") opt.compile_flags &= ~CF_AUTO_ZERO;
        else if (a.rfind("-ftrivial-auto-var-init=", 0) == 0) unsupported_arm = a;
        else if (a == "-fPIC" || a == "-fpic" || a == "-fpie" || a == "-fPIE") pic_mode = a;
        else if (a == "-fno-PIC" || a == "-fno-pic") pic_mode.clear();
        else if (a == "-mbranch-protection=pac-ret") opt.compile_flags |= CF_A64_PAC_RET;
        else if (a == "-mbranch-protection=none") opt.compile_flags &= ~CF_A64_PAC_RET;
        else if (a == "-fpatchable-function-entry=4,2") opt.compile_flags |= CF_A64_PATCH_4_2;
        else if (a == "-fpatchable-function-entry=0") opt.compile_flags &= ~CF_A64_PATCH_4_2;
        else if (a == "-ffunction-sections") opt.compile_flags |= CF_FUNC_SECTIONS;
        else if (a == "-fno-function-sections") opt.compile_flags &= ~CF_FUNC_SECTIONS;
        else if (a == "-fdata-sections") opt.compile_flags |= CF_DATA_SECTIONS;
        else if (a == "-fno-data-sections") opt.compile_flags &= ~CF_DATA_SECTIONS;
        else if (a == "-fvisibility=hidden") opt.compile_flags |= CF_VIS_HIDDEN;
        else if (a == "-fvisibility=default") opt.compile_flags &= ~CF_VIS_HIDDEN;
        else if (a == "-falign-functions=4" || a == "-falign-functions=8" ||
                 a == "-falign-functions=16" || a == "-falign-functions=32") {
            opt.compile_flags &= ~(CF_ALIGN_8 | CF_ALIGN_16 | CF_ALIGN_32);
            if (a != "-falign-functions=4") {
                opt.compile_flags |= a == "-falign-functions=8" ? CF_ALIGN_8 :
                                     a == "-falign-functions=16" ? CF_ALIGN_16 : CF_ALIGN_32;
            }
        }
        else if (a == "-flto" || a.rfind("-flto=", 0) == 0) lto = true;
        else if (a == "-fno-lto") lto = false;
        else if (a == "-ffat-lto-objects") fat_lto = true;
        else if (a == "-fno-fat-lto-objects") fat_lto = false;
        else if (a.rfind("-mbranch-protection=", 0) == 0 || a.rfind("-fvisibility=", 0) == 0 ||
                 a.rfind("-falign-functions=", 0) == 0 || a.rfind("-fpatchable-function-entry=", 0) == 0 ||
                 a == "-mbig-endian" || a == "-S" || a == "-mabi=ilp32")
            unsupported_arm = a;
        else if (a == "-funsigned-char") { opt.compile_flags |= CF_UNSIGNED_CHAR; }
        else if (a == "-fsigned-char") { opt.compile_flags &= ~CF_UNSIGNED_CHAR; }
        // This subset has no constructors or destructors and never eliminates
        // stores based on object lifetime.
        else if (a == "-flifetime-dse=1") lifetime_dse = true;
        else if (a == "-std=c++17" || a == "-std=gnu++17") {
            cxx_std = true;
            opt.compile_flags &= ~CF_STRICT_ANSI;
            if (a == "-std=c++17") opt.compile_flags |= CF_STRICT_ANSI;
        }
        else if (a == "-std=gnu11" || a == "-std=c11" || a == "-std=gnu17" || a == "-std=c17") {
            opt.is_c11 = true;
            opt.compile_flags &= ~(CF_C17 | CF_STRICT_ANSI);
            if (a == "-std=c17" || a == "-std=gnu17") opt.compile_flags |= CF_C17;
            if (a == "-std=c11" || a == "-std=c17") opt.compile_flags |= CF_STRICT_ANSI;
        }
        else if ((a == "-l" || a == "-L") && i + 1 < argc) { opt.link_flags.push_back(a + argv[++i]); }
        else if (a.rfind("-l", 0) == 0 || a.rfind("-L", 0) == 0 || a.rfind("-Wl,", 0) == 0 ||
                 a == "-pthread" || a == "-static" || a == "-shared" || a == "-rdynamic") {
            if (a == "-pthread") opt.defines.emplace_back("_REENTRANT=1");
            opt.link_flags.push_back(a);
        }
        else if (a.rfind("-x", 0) == 0) {
            language = a.size() > 2 ? a.substr(2) : (i + 1 < argc ? argv[++i] : "");
            if (language != "c" && language != "c++" && language != "rust" && language != "none")
                unsupported_arm = "-x " + language;
        }
        else if (a == "-MD" || a == "-MMD") { opt.deps = true; opt.dep_system = a == "-MD"; }
        else if (a == "-MP") opt.dep_phony = true;
        else if (a.rfind("-Wp,-MMD,",0) == 0 || a.rfind("-Wp,-MD,",0) == 0) {
            opt.deps = true;
            opt.dep_system = a.rfind("-Wp,-MD,",0) == 0;
            opt.dep_file = a.substr(opt.dep_system ? 8 : 9);
            if (opt.dep_file.empty()) return false;
        }
        else if (a.rfind("-MF",0) == 0 || a.rfind("-MT",0) == 0 || a.rfind("-MQ",0) == 0) {
            if (a.size() == 3 && i + 1 == argc) return false;
            std::string value = a.size() == 3 ? argv[++i] : a.substr(3);
            if (a[2] == 'F') opt.dep_file = value;
            else opt.dep_targets.push_back(a[2] == 'Q' ? make_quote(value) : value);
        }
        else if (a.size() > 1 && a[0] == '@') {
            std::ifstream ifs(a.substr(1));
            std::string line;
            // Distinguish Kbuild's literal cfg arguments from C file lists.
            // Keep ordinary @input lists unsupported for Rust.
            if (std::getline(ifs, line) && line.rfind("--cfg=", 0) == 0) {
                if (!rust_cfg.response(ifs, line)) {
                    fprintf(stderr, "gpucc: invalid or unsupported Rust cfg file %s\n", a.c_str());
                    return false;
                }
                continue;
            }
            if (unsupported_rust.empty()) unsupported_rust = a;
            do {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
                if (!line.empty()) add_input(line);
            } while (std::getline(ifs, line));
        } else if (a[0] == '-') {
            if (a.rfind("-W",0)==0) unknown_warn = a;
            else if (a.rfind("-O",0)==0 || a.rfind("-fopt",0)==0) ignored_optimize = a;
            else if (a.rfind("-fdiagnostics-",0)==0) ignored_opt = a;
            else unused_arg = a;
            // A code-generation option must never silently change the
            // requested ARM ABI or optimization policy.
            if (a != "-g0" && a.rfind("-fdiagnostics-", 0) != 0 &&
                (a.rfind("-f", 0) == 0 || a.rfind("-m", 0) == 0 || a.rfind("-O", 0) == 0 ||
                 a.rfind("-std=", 0) == 0 || a.rfind("-g", 0) == 0 || a.rfind("-x", 0) == 0))
                unsupported_arm = a;
        } else if (has_suffix(a, ".o") || has_suffix(a, ".a") || has_suffix(a, ".so")) {
            opt.link_inputs.push_back(a);
        } else {
            add_input(a);
        }
    }
    if (!opt.rust && !rust_cfg.entries.empty()) {
        fprintf(stderr, "gpucc: --cfg requires a Rust input\n");
        return false;
    }
    if (opt.rust) {
        if (!(opt.compile_flags & CF_AARCH64) || windows || targets != 1 || !opt.compile_only ||
            opt.inputs.size() != 1 || !opt.link_inputs.empty() || !unsupported_rust.empty()) {
            fprintf(stderr, "gpucc: Rust requires one AArch64 Linux input and -c%s%s\n",
                    unsupported_rust.empty() ? "" : ", unsupported argument ", unsupported_rust.c_str());
            return false;
        }
        opt.rust_cfg = rust_cfg.pack();
        opt.nostdinc = true;
        freestanding = true;
    }
    if (opt.cxx && (!(opt.compile_flags & CF_AARCH64) || opt.inputs.size() != 1 || opt.is_c11)) {
        fprintf(stderr, "gpucc: C++ requires one AArch64 input and a C++17 dialect\n");
        return false;
    }
    if (!opt.cxx && (cxx_std || lifetime_dse || opt.nostdincxx)) {
        fprintf(stderr, "gpucc: C++ option requires a C++ input\n");
        return false;
    }
    if (!(opt.compile_flags & CF_AARCH64)) opt.data_asm = false;
    const size_t cli_define_count = opt.defines.size();
    if (windows) {
        if (opt.cxx || !unsupported_coff.empty() || targets!=1 || !opt.compile_only || opt.inputs.size()!=1 ||
            !has_suffix(opt.inputs[0], ".c") || !opt.link_inputs.empty()) {
            fprintf(stderr, "gpucc: ARM64 COFF requires one target and -c with one .c input%s%s\n",
                    unsupported_coff.empty() ? "" : ", unsupported argument ", unsupported_coff.c_str());
            return false;
        }
        // Leave space for the target builtins in the 2048-entry predefine table.
        if (cli_define_count > 1024) {
            fprintf(stderr, "gpucc: ARM64 COFF supports at most 1024 -D options\n");
            return false;
        }
        for (const auto& def : opt.defines) {
            if (!valid_coff_define(def)) {
                fprintf(stderr, "gpucc: ARM64 COFF: unsupported definition '-D%s'\n", def.c_str());
                return false;
            }
        }
        opt.nostdinc = true; // no Linux or LP64 compiler resource headers
        char_set = true;     // Windows ARM64 defaults to signed char
        if (mingw) {
            opt.defines.emplace_back("__MINGW32__=1");
            opt.defines.emplace_back("__MINGW64__=1");
        } else opt.defines.emplace_back("_M_ARM64=1");
    }
    if (opt.compile_flags & CF_AARCH64) {
        if (opt.preprocess_only || opt.compile_only) {
            if (!opt.link_inputs.empty()) unused_arg=opt.link_inputs.front();
            for (const auto& flag : opt.link_flags)
                if (flag!="-pthread") unused_arg=flag;
        }
        if (!opt.deps) {
            if (!opt.dep_file.empty()) ignored_opt="-MF";
            if (!opt.dep_targets.empty()) ignored_opt="-MT/-MQ";
            if (opt.dep_phony) ignored_opt="-MP";
        }
        if (!opt.preprocess_only && no_markers) ignored_opt="-P";
        if (tune_x3 && !(opt.compile_flags & CF_A64_OPT)) ignored_optimize="-mtune=cortex-x3";
        auto driver_error = [&](uint64_t bit, const std::string& arg, const char* category) {
            if (!(error_flags & bit) || arg.empty()) return false;
            fprintf(stderr,"gpucc: AArch64: %s: '%s' [-Werror=%s]\n",
                    a64_severity(true,opt.warnings.color),arg.c_str(),category);
            return true;
        };
        if (driver_error(unknown_warning,unknown_warn,"unknown-warning-option") ||
            driver_error(unused_argument,unused_arg,"unused-command-line-argument") ||
            driver_error(ignored_option,ignored_opt,"option-ignored") ||
            driver_error(ignored_optimization,ignored_optimize,"ignored-optimization-argument")) return false;
        if (opt.warnings.enabled & AW_INCLUDE_DIR) {
            bool error = opt.warnings.errors & AW_INCLUDE_DIR;
            bool missing = false;
            for (const auto* paths : {&opt.inc_dirs,&opt.system_dirs}) {
                for (const auto& path : *paths) {
                    std::error_code ec;
                    if (std::filesystem::is_directory(path,ec)) continue;
                    missing = true;
                    fprintf(stderr,"gpucc: AArch64: %s: include directory '%s' unavailable [-W%smissing-include-dirs]\n",
                            a64_severity(error,opt.warnings.color), path.c_str(), error ? "error=" : "");
                }
            }
            if (missing && error) return false;
        }
        if (opt.layout.kind == 2) {
            opt.compile_flags |= CF_A64_GNU;
            if (optimize_size) opt.compile_flags |= CF_A64_OPT_SIZE;
            if (!unwind_explicit) opt.compile_flags |= CF_A64_UNWIND;
        }
        if (explicit_addrsig && opt.layout.kind != 1) unsupported_arm = "-faddrsig requires --elf-layout=llvm";
        if (stack_strong) {
            if (!sysreg && !sp_el0 && guard_offset < 0)
                opt.compile_flags |= CF_STACK_GLOBAL;
            else if (sysreg && sp_el0 && guard_offset >= 0)
                opt.compile_flags |= CF_STACK_SYSREG | (uint32_t(guard_offset) << 16);
            else unsupported_arm = "incomplete or incompatible stack protector guard options";
        }
        if (unsupported_blanket_error) unsupported_arm = "-Werror";
        if (lto || fat_lto) unsupported_arm = lto ? "-flto" : "-ffat-lto-objects";
        if (opt.data_asm) {
            if (opt.inputs.size()!=1 || (!opt.compile_only && !opt.preprocess_only) ||
                opt.layout.kind==2 || dwarf || explicit_addrsig)
                unsupported_arm = "assembly requires one .S input, -c or -E -P, no debug info and native or LLVM layout";
            opt.defines.emplace_back("__ASSEMBLER__=1");
        }
        if (!unsupported_arm.empty()) {
            fprintf(stderr, "gpucc: AArch64: unsupported option or input '%s'\n", unsupported_arm.c_str());
            return false;
        }
        if (opt.arch != ARCH_D_IR_PIPELINE) {
            fprintf(stderr, "gpucc: AArch64 requires --arch=D\n");
            return false;
        }
        opt.compile_flags |= error_flags & ~driver_errors;
        // Preserve the parser's inline error trace for promoted checks.
        if (opt.warnings.errors & AW_VLA) opt.compile_flags |= CF_ERR_VLA;
        if (opt.warnings.errors & AW_POINTER_ARITH) opt.compile_flags |= CF_ERR_POINTER_ARITH;
        if (dwarf) opt.compile_flags |= CF_A64_DWARF4;
        if (tune_x3 && !optimize_size && (opt.compile_flags & CF_A64_OPT) &&
            !(opt.compile_flags & (CF_ALIGN_8 | CF_ALIGN_16)))
            opt.compile_flags |= CF_ALIGN_32;
        if (opt.compile_flags & CF_A64_V82) {
            opt.defines.emplace_back("__ARM_FEATURE_ATOMICS=1");
            opt.defines.emplace_back("__ARM_FEATURE_CRC32=1");
            if (!(opt.compile_flags & CF_NO_SSE)) opt.defines.emplace_back("__ARM_FEATURE_QRDMX=1");
        }
        if (!(opt.compile_flags & CF_NO_SSE)) {
            opt.defines.emplace_back("__ARM_NEON=1");
            opt.defines.emplace_back("__ARM_NEON_FP=0xE");
        }
        if ((opt.compile_flags & CF_A64_CRYPTO) && !(opt.compile_flags & CF_NO_SSE)) {
            for (const char* feature : {"__ARM_FEATURE_CRYPTO=1",
                                        "__ARM_FEATURE_AES=1", "__ARM_FEATURE_SHA2=1"})
                opt.defines.emplace_back(feature);
        }
        if (!(opt.compile_flags & CF_NO_SSE) || (opt.compile_flags & CF_A64_V82)) {
            // Use gpucc's intrinsic definitions ahead of foreign compiler
            // resource headers, preserving explicit -I overrides and -nostdinc.
            bool resource = !opt.nostdinc;
            for (const auto& dir : opt.system_dirs)
                if (access((dir + "/arm_neon.h").c_str(), R_OK) == 0 ||
                    access((dir + "/arm_acle.h").c_str(), R_OK) == 0) resource = true;
            if (resource) opt.system_dirs.insert(opt.system_dirs.begin(), opt.builtin_inc + "/aarch64");
        }
        if (freestanding) opt.compile_flags |= CF_FREESTANDING;
        if (freestanding || no_builtin) opt.compile_flags |= CF_NO_BUILTIN;
        if (no_trapping_math) opt.defines.emplace_back("__NO_TRAPPING_MATH__=1");
        if (opt.compile_flags & CF_NO_MATH_ERRNO) opt.defines.emplace_back("__NO_MATH_ERRNO__=1");
        if (opt.compile_flags & CF_A64_OPT) opt.defines.emplace_back("__OPTIMIZE__=1");
        if (!(opt.compile_flags & CF_STRICT_ALIGN)) opt.defines.emplace_back("__ARM_FEATURE_UNALIGNED=1");
        if (optimize_size) opt.defines.emplace_back("__OPTIMIZE_SIZE__=1");
        if (!pic_mode.empty()) {
            opt.compile_flags &= ~CF_KERNEL_MODEL;
            const char* level = (pic_mode[2] == 'P') ? "=2" : "=1";
            opt.defines.push_back(std::string("__PIC__") + level);
            opt.defines.push_back(std::string("__pic__") + level);
            if (pic_mode == "-fpie" || pic_mode == "-fPIE") {
                opt.defines.push_back(std::string("__PIE__") + level);
                opt.defines.push_back(std::string("__pie__") + level);
            } else opt.compile_flags |= CF_A64_PIC;
        }
        opt.defines.push_back(freestanding ? "__STDC_HOSTED__=0" : "__STDC_HOSTED__=1");
        // Command-line definitions take precedence over target predefines.
        if (windows) std::rotate(opt.defines.begin(), opt.defines.begin() + cli_define_count, opt.defines.end());
        if (!char_set) opt.compile_flags |= CF_UNSIGNED_CHAR;
    } else {
        opt.compile_flags &= ~(CF_A64_V82 | CF_ALIGN_16 | CF_ALIGN_32 | CF_A64_NO_TAIL | CF_A64_CRYPTO | CF_A64_AS_V85 | CF_A64_UNWIND | CF_A64_PAC_RET | CF_A64_PATCH_4_2 | CF_VIS_HIDDEN | CF_ALIGN_8 | CF_FUNC_SECTIONS | CF_DATA_SECTIONS | CF_A64_PIC | CF_AUTO_ZERO |
                               CF_A64_OPT | CF_A64_OPT3 | CF_STRICT_ALIGN | CF_A64_TINY | CF_NO_MATH_ERRNO |
                               CF_NO_BUILTIN_MEMCPY | CF_NO_BUILTIN_MEMSET | CF_NO_BUILTIN_MEMMOVE);
    }
    if (opt.cxx && !opt.nostdinc && !opt.nostdincxx) arm64_cxx_dirs(opt.system_dirs);
    opt.inc_dirs.insert(opt.inc_dirs.end(),opt.system_dirs.begin(),opt.system_dirs.end());
    if ((opt.layout.kind && !(opt.compile_flags & CF_AARCH64)) ||
        (!opt.layout.kind && strcmp(opt.layout.ident,"gpucc"))) {
        fprintf(stderr,"gpucc: ELF layout options require an AArch64 target and --elf-layout\n");
        return false;
    }
    if (opt.preprocess_only) {
        if (!no_markers || opt.inputs.size() != 1 || !opt.out_dir.empty() ||
            !opt.emit_archive.empty() || opt.profile || !opt.link_inputs.empty()) {
            fprintf(stderr, "gpucc: preprocessing requires -E -P, one input and no archive or profile\n");
            return false;
        }
        opt.compile_only = true;
    }
    if (!pending_defines.empty()) {
        if (!(opt.compile_flags & CF_AARCH64) || windows || opt.cxx || opt.rust || opt.data_asm) {
            fprintf(stderr,"gpucc: --input-define requires ARM64 Linux C inputs\n");
            return false;
        }
        if (!resolve_input_defines(opt.inputs.size(), opt.defines, pending_defines, opt.input_defines)) {
            fprintf(stderr,"gpucc: invalid --input-define=N:NAME[=VALUE] for %zu inputs\n",opt.inputs.size());
            return false;
        }
    }
    if (opt.force_includes.size() > 8) {
        fprintf(stderr, "gpucc: at most eight forced includes are supported\n");
        return false;
    }
    if (opt.deps && (opt.dep_file == "-" || (!opt.dep_file.empty() && opt.inputs.size() > 1))) {
        fprintf(stderr,"gpucc: dependency output requires a separate file for each input\n");
        return false;
    }
    return !opt.inputs.empty();
}

// ============================================================
// Persistent GPU + Host State for Resident Daemon Mode
// ============================================================
struct DaemonState {
    DaemonVfsCache    vfs_cache;
    PersistentVfsSlab vfs_slab;
    DaemonVfsSnapshot vfs_snap;
    GpuPchContext     cached_pch;
    uint64_t          cached_pch_sig_lo = 0;
    uint64_t          cached_pch_sig_hi = 0;
    bool              cached_pch_valid = false;
    TokenStreamSoA    ts{};
    TuDesc*           d_tus = nullptr;
    size_t            d_tus_cap = 0;
    int8_t*           d_tu_pch_id = nullptr;
    size_t            d_pch_id_cap = 0;
    uint8_t*          h_pinned[2] = {nullptr, nullptr};
    size_t            h_pinned_cap = 0;
    size_t            last_big_tus = 0;

    void invalidate_vram_caches() {
        vfs_snap.invalidate();
        if (cached_pch_valid) {
            gpu_release_multi_pch(cached_pch);
            cached_pch_valid = false;
            cached_pch_sig_lo = 0;
            cached_pch_sig_hi = 0;
        }
    }

    void init_once() {
        cudaFree(0);
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 49152));
        (void)gpu_dev_info();
        bool high_vram = (gpu_dev_info().vram_bytes >= (20ULL << 30));
        h_pinned_cap = high_vram ? (160ULL * 1024 * 1024) : (64ULL * 1024 * 1024);
        CUDA_CHECK(cudaMallocHost(&h_pinned[0], h_pinned_cap));
        CUDA_CHECK(cudaMallocHost(&h_pinned[1], h_pinned_cap));
        // Pre-allocate pinned host upload buffer (64MB) for 24 GB/s VFS H2D!
        vfs_cache.ensure_pinned_upload(64ULL * 1024 * 1024);
        // Pre-warm host VFS thread pool
        global_vfs_pool().parallel_for(16, [](size_t){}, 1);
    }

    void release_big_gpu_pools_if_low_vram(size_t num_tus) {
        if (num_tus < 256 && last_big_tus < 256) return;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return;
        // Keep VRAM pools 100% hot across repeated runs of the same project!
        // Only release pools if switching between different giant projects (or critically low VRAM < 512 MiB).
        bool same_giant = (num_tus >= 256 && num_tus == last_big_tus);
        bool switching_giant = (num_tus >= 256 && last_big_tus >= 256 && num_tus != last_big_tus && free_b < (12ULL << 30));
        bool critical_low = (!same_giant && num_tus >= 256 && free_b < (4ULL << 30)) ||
                            (!same_giant && free_b < (512ULL << 20)) ||
                            (free_b < (64ULL << 20));
        if (switching_giant || critical_low) {
            if (ts.d_src) cudaFree(ts.d_src);
            if (ts.d_kind) {
                cudaFree(ts.d_kind); cudaFree(ts.d_off); cudaFree(ts.d_len); cudaFree(ts.d_val);
                cudaFree(ts.d_flags); cudaFree(ts.d_match); cudaFree(ts.d_depth);
                if (ts.d_line) cudaFree(ts.d_line);
            }
            ts = {}; // zero ALL pointers cleanly (never double-cudaFree!)
            invalidate_vram_caches();
            gpu_arch_d_release_pool();
            gpu_frontend_release_cache();
        }
        if (num_tus >= 256) last_big_tus = num_tus;
    }

    TuDesc* ensure_d_tus(size_t n) {
        if (n > d_tus_cap) {
            if (d_tus) CUDA_CHECK(cudaFree(d_tus));
            CUDA_CHECK(cudaMalloc(&d_tus, sizeof(TuDesc) * n));
            d_tus_cap = n;
        }
        return d_tus;
    }

    int8_t* ensure_d_pch_id(size_t n) {
        if (n > d_pch_id_cap) {
            if (d_tu_pch_id) CUDA_CHECK(cudaFree(d_tu_pch_id));
            CUDA_CHECK(cudaMalloc(&d_tu_pch_id, n));
            d_pch_id_cap = n;
        }
        return d_tu_pch_id;
    }
};

struct WriteJob {
    const uint8_t* base_ptr = nullptr;
    std::vector<uint8_t> fallback_buf;
    std::vector<uint32_t> tu_off;
    std::vector<uint32_t> tu_size;
    OutputSink sink;
    bool append_archive = false;
    bool precreated = false;
};

static void write_all_parallel(const WriteJob& j, bool& err) {
    if (!j.sink.archive_path.empty()) {
        size_t n = j.tu_off.size();
        std::vector<const uint8_t*> ptrs(n);
        std::vector<size_t> sizes(n);
        for (size_t i = 0; i < n; i++) {
            ptrs[i] = j.base_ptr + j.tu_off[i];
            sizes[i] = j.tu_size[i];
        }
        if (!write_gnu_ar_archive(j.sink.archive_path, j.sink.rel_names, ptrs, sizes, j.append_archive)) {
            err = true;
        }
        return;
    }

    const bool fast_notrunc = (j.precreated && j.sink.dir_fd >= 0);
    auto write_one = [&](size_t i) -> bool {
        int fd = -1;
        if (fast_notrunc && i < j.sink.rel_names.size()) {
            fd = ::openat(j.sink.dir_fd, j.sink.rel_names[i].c_str(), O_WRONLY, 0644);
        }
        if (fd < 0) {
            fd = (j.sink.dir_fd >= 0 && i < j.sink.rel_names.size())
                     ? ::openat(j.sink.dir_fd, j.sink.rel_names[i].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644)
                     : ::open(j.sink.paths[i].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        }
        if (fd < 0) { fprintf(stderr, "gpucc: failed to write %s\n", j.sink.paths[i].c_str()); return false; }
        const uint8_t* p = j.base_ptr + j.tu_off[i];
        size_t sz = j.tu_size[i], done = 0;
        while (done < sz) {
            ssize_t w = ::write(fd, p + done, sz - done);
            if (w <= 0) { ::close(fd); return false; }
            done += (size_t)w;
        }
        ::close(fd);
        return true;
    };
    size_t n = j.sink.paths.size();
    if (n <= 2) {
        for (size_t i = 0; i < n; i++) if (!write_one(i)) { err = true; return; }
        return;
    }
    if (fast_notrunc || n < 64) {
        // Pre-created 0-byte files have ZERO O_CREAT/O_TRUNC inode lock contention ->
        // scale cleanly across all 16 pre-warmed threads in global_vfs_pool() (130ms -> ~14ms on 1,891 files!)
        std::atomic<bool> ok{true};
        global_vfs_pool().parallel_for(n, [&](size_t i) {
            if (!write_one(i)) ok.store(false, std::memory_order_relaxed);
        }, 2);
        if (!ok.load()) err = true;
        return;
    }
    // Un-precreated fallback: 4-6 threads avoids directory inode lock contention on overlayfs/ext4
    unsigned nthr = std::thread::hardware_concurrency();
    if (nthr > 6) nthr = 6;
    if (nthr < 2) nthr = 2;
    if (nthr > n) nthr = (unsigned)n;
    std::atomic<size_t> next_i{0};
    std::atomic<bool> ok{true};
    std::vector<std::thread> ths;
    ths.reserve(nthr);
    for (unsigned t = 0; t < nthr; t++) {
        ths.emplace_back([&]() {
            while (true) {
                size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                if (!write_one(i)) ok = false;
            }
        });
    }
    for (auto& th : ths) th.join();
    if (!ok.load()) err = true;
}

// ============================================================
// Core Compilation Driver (works identically in Cold-Start AND Daemon Mode!)
// ============================================================
static int run_compile(const CliOpts& opt, DaemonState* daemon) {
    int out_dir_fd = -1;
    if (!opt.out_dir.empty() && opt.emit_archive.empty()) {
        out_dir_fd = ::open(opt.out_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (out_dir_fd < 0) {
            std::error_code ec;
            std::filesystem::create_directories(opt.out_dir, ec);
            out_dir_fd = ::open(opt.out_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        }
    }

    // Detect duplicate basenames across inputs (fast string scan — zero std::filesystem!)
    std::unordered_map<std::string, int> stem_counts;
    stem_counts.reserve(opt.inputs.size() * 2 + 16);
    for (const auto& p : opt.inputs) stem_counts[fast_stem(p)]++;

    // Cold-start overlap: start CUDA context init in background thread IN PARALLEL with HostVfsBuilder!
    std::thread cuda_init_thr;
    if (!daemon) {
        cuda_init_thr = std::thread([]() {
            cudaFree(0);
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 49152));
            (void)gpu_dev_info();
        });
    }

    auto wall_t0 = std::chrono::high_resolution_clock::now();
    CompileProfile tot{};
    tot.total_tus = (uint32_t)opt.inputs.size();

    // Phase 0A/0B: Host VFS Discovery + Single-Slab H2D Upload
    // In --daemon mode: 100%-sound Tier-1 VRAM Snapshot (mtime+size+ino+dir validated!) reuses
    // GpuVfs + Pass0 + Template + HeaderCache + Multi-PCH in VRAM in ~2ms (ZERO H2D, ZERO Pass0, ZERO PCH!)
    auto t0 = std::chrono::high_resolution_clock::now();
    HostVfsBuilder vfs_b;
    if (opt.rust) vfs_b.raw_source_limit = rust_source_limit;
    GpuVfs vfs{};
    MultiPchPlan pch_plan;
    bool enable_pch = !opt.deps && !opt.cxx && !opt.rust && !(opt.compile_flags & CF_A64_COFF) &&
                      !opt.layout.kind && opt.warnings.enabled == 0 &&
                      (opt.arch == ARCH_D_IR_PIPELINE && opt.inputs.size() >= 16 && getenv("GPUCC_NO_PCH") == nullptr);
    uint32_t max_pchs = 0u;
    if (enable_pch) {
        bool high_vram = daemon ? (gpu_dev_info().vram_bytes >= (20ULL << 30)) : true;
        size_t n_in = opt.inputs.size();
        if (n_in >= 400)      max_pchs = high_vram ? 20u : 12u;
        else if (n_in >= 128) max_pchs = 8u;
        else                  max_pchs = 4u;
        if (const char* env_pchs = getenv("GPUCC_MAX_PCHS")) {
            int v = atoi(env_pchs);
            if (v >= 0 && v <= 32) max_pchs = (uint32_t)v;
        }
    }

    std::string env_key, req_key;
    if (daemon) {
        daemon->release_big_gpu_pools_if_low_vram(opt.inputs.size());
        char cwdbuf[4096];
        std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        env_key.reserve(1024);
        env_key.append(cwd); env_key.push_back('\0');
        env_key.append(std::to_string(opt.compile_flags)); env_key.push_back('\0');
        env_key.push_back(opt.is_c11 ? '1' : '0');
        env_key.push_back(opt.rust ? 'R' : opt.cxx ? '1' : '0');
        env_key.push_back(opt.nostdinc ? '1' : '0');
        env_key.push_back('\0');
        env_key.append(opt.builtin_inc); env_key.push_back('\0');
        for (const auto& s : opt.inc_dirs) { env_key.append("I:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.defines) { env_key.append("D:"); env_key.append(s); env_key.push_back('\0'); }
        for (size_t i = 0; i < opt.input_defines.size(); ++i) {
            env_key.append("T:").append(std::to_string(i)).push_back('\0');
            for (const auto& def : opt.input_defines[i]) env_key.append("TD:").append(def).push_back('\0');
        }
        for (const auto& s : opt.macro_maps) { env_key.append("M:"); env_key.append(s); env_key.push_back('\0'); }
        for (const auto& s : opt.force_includes) { env_key.append("F:"); env_key.append(s); env_key.push_back('\0'); }

        req_key.reserve(env_key.size() + opt.inputs.size() * 64 + 64);
        req_key.append(env_key);
        req_key.push_back(enable_pch ? 'P' : 'N');
        req_key.push_back(getenv("GPUCC_NO_COMP_PCH") ? 'S' : 'C');
        req_key.append(std::to_string(max_pchs)); req_key.push_back('\0');
        for (const auto& s : opt.inputs) { req_key.append(s); req_key.push_back('\0'); }
    }

    std::vector<int32_t> all_tu_fids;
    std::vector<uint64_t> tu_tail_weights;
    bool vfs_tier1_hit = false;
    uint64_t cur_pch_sig_lo = 0, cur_pch_sig_hi = 0;
    bool have_tracking = false;
    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;

    if (daemon && daemon->vfs_snap.valid && daemon->vfs_snap.req_key == req_key &&
        daemon->vfs_snap.validate_disk_unchanged())
    {
        vfs_tier1_hit   = true;
        vfs             = daemon->vfs_snap.cached_vfs;
        all_tu_fids     = daemon->vfs_snap.cached_tu_fids;
        tu_tail_weights = daemon->vfs_snap.cached_tu_weights;
        pch_plan        = daemon->vfs_snap.cached_pch_plan;
        cur_pch_sig_lo  = daemon->vfs_snap.pch_sig_lo;
        cur_pch_sig_hi  = daemon->vfs_snap.pch_sig_hi;
        if (getenv("GPUCC_TRACE")) {
            fprintf(stderr, "[TRACE-VFS] Daemon Tier-1 VRAM VFS+Pass0 cache HIT (%zu files, %zu dirs validated)\n",
                    daemon->vfs_snap.tracked_files.size(), daemon->vfs_snap.tracked_dirs.size());
            fflush(stderr);
        }
    } else {
        if (daemon) daemon->vfs_snap.invalidate();
        all_tu_fids = vfs_b.build_host(
            opt.inputs, opt.inc_dirs, opt.builtin_inc, opt.defines,
            opt.force_includes, opt.nostdinc, opt.compile_flags, opt.is_c11,
            enable_pch ? &pch_plan : nullptr, max_pchs,
            daemon ? &daemon->vfs_cache : nullptr, opt.macro_maps, opt.cxx, opt.input_defines);
        if (all_tu_fids.empty() && !opt.inputs.empty()) {
            if (cuda_init_thr.joinable()) cuda_init_thr.join();
            if (out_dir_fd >= 0) ::close(out_dir_fd);
            return 1;
        }
        uint32_t pre_batch = opt.batch_size;
        if (!opt.batch_size_explicit && daemon) {
            size_t vram = gpu_dev_info().vram_bytes;
            if (vram >= (64ULL << 30))      pre_batch = 400u;
            else if (vram >= (32ULL << 30)) pre_batch = 256u;
        }
        if (all_tu_fids.size() > pre_batch) {
            vfs_b.compute_tu_tail_weights(all_tu_fids, tu_tail_weights);
        }

        // Join background CUDA init thread right before H2D upload!
        if (cuda_init_thr.joinable()) {
            cuda_init_thr.join();
            // Reset wall_t0 to post-CUDA-init (matches baseline wall definition; proc_wall captures true cold start!)
            wall_t0 = std::chrono::high_resolution_clock::now();
            t0 = wall_t0;
        }

        // Phase 0B: Single-Slab Bulk H2D Upload
        if (daemon) {
            gpu_frontend_invalidate_pp_cache();
            have_tracking = vfs_b.collect_tracking_and_pch_sig(
                env_key, pch_plan, tracked_files, tracked_dirs, cur_pch_sig_lo, cur_pch_sig_hi);
        }
        vfs_b.upload_to_gpu(vfs, daemon ? &daemon->vfs_slab : nullptr);
        if (daemon && have_tracking) {
            daemon->vfs_snap.req_key           = req_key;
            daemon->vfs_snap.tracked_files     = std::move(tracked_files);
            daemon->vfs_snap.tracked_dirs      = std::move(tracked_dirs);
            daemon->vfs_snap.cached_vfs        = vfs;
            daemon->vfs_snap.cached_tu_fids    = all_tu_fids;
            daemon->vfs_snap.cached_tu_weights = tu_tail_weights;
            daemon->vfs_snap.cached_pch_plan   = pch_plan;
            daemon->vfs_snap.pch_sig_lo        = cur_pch_sig_lo;
            daemon->vfs_snap.pch_sig_hi        = cur_pch_sig_hi;
            daemon->vfs_snap.valid             = true;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    tot.host_vfs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    uint32_t total_tus = (uint32_t)all_tu_fids.size();
    uint32_t batch_size = opt.batch_size;
    if (!opt.batch_size_explicit && total_tus > batch_size) {
        size_t vram = gpu_dev_info().vram_bytes;
        if (vram >= (64ULL << 30))      batch_size = 400u;
        else if (vram >= (32ULL << 30)) batch_size = 256u;
    }
    uint32_t num_waves = (total_tus + batch_size - 1) / batch_size;
    const char* arch_name = (opt.arch == ARCH_A_TU_THREAD) ? "A" :
                            (opt.arch == ARCH_B_TU_WARP)   ? "B" :
                            (opt.arch == ARCH_C_FUNC_DIRECT) ? "C" : "D";

    // Tail-Wave Scheduling (multi-wave builds):
    // Wave 0..W-2 CPU Mini-GAS+Disk runs hidden behind Wave 1..W-1 GPU; ONLY the final wave's CPU+Disk
    // adds to wall time! Place the lightest/purest TUs in the FINAL wave and interleave heavier/top_asm
    // TUs across Waves 0..W-2 (balanced VRAM & GPU load), preserving exact original `gidx` filenames!
    std::vector<uint32_t> wave_order(total_tus);
    for (uint32_t i = 0; i < total_tus; i++) wave_order[i] = i;
    if (num_waves > 1 && !getenv("GPUCC_NO_TAIL_SCHED") && tu_tail_weights.size() == total_tus) {
        std::vector<uint32_t> sorted_idx(total_tus);
        for (uint32_t i = 0; i < total_tus; i++) sorted_idx[i] = i;
        std::sort(sorted_idx.begin(), sorted_idx.end(), [&](uint32_t a, uint32_t b) {
            if (tu_tail_weights[a] != tu_tail_weights[b]) return tu_tail_weights[a] > tu_tail_weights[b];
            return a < b;
        });
        uint32_t early_waves = num_waves - 1;
        uint32_t early_cnt   = early_waves * batch_size;
        uint32_t last_cnt    = total_tus - early_cnt;
        // Final wave gets the lightest/purest `last_cnt` TUs
        for (uint32_t i = 0; i < last_cnt; i++) {
            wave_order[early_cnt + i] = sorted_idx[early_cnt + i];
        }
        // Interleave heavier `early_cnt` TUs round-robin across Waves 0..early_waves-1
        std::vector<uint32_t> w_fill(early_waves, 0);
        for (uint32_t r = 0; r < early_cnt; r++) {
            uint32_t w = r % early_waves;
            wave_order[w * batch_size + w_fill[w]++] = sorted_idx[r];
        }
    }

    // Precompute wave-ordered output paths & basenames (using original `orig_idx` for duplicate stems!)
    std::vector<std::string> all_out_paths(total_tus);
    std::vector<std::string> all_rel_names(total_tus);
    for (uint32_t pos = 0; pos < total_tus; pos++) {
        uint32_t orig_idx = wave_order[pos];
        bool dup = stem_counts[fast_stem(opt.inputs[orig_idx])] > 1;
        if (total_tus == 1 && !opt.out_file.empty()) {
            all_out_paths[pos] = opt.out_file;
            all_rel_names[pos] = fast_stem(opt.out_file) + ".o";
        } else {
            make_obj_names(opt.inputs[orig_idx], opt.out_dir, orig_idx, dup,
                           all_out_paths[pos], all_rel_names[pos]);
        }
    }

    // Background --outdir 0-byte Pre-Creator:
    // On overlayfs/ext4, O_CREAT+O_TRUNC for 1,891 files takes ~120ms serially on dir inode lock,
    // while O_WRONLY into already-created 0-byte files scales to 16 threads in ~14ms!
    // Pre-create all empty `.o` files on 4 CPU threads CONCURRENTLY with the GPU compile -> 0ms critical path!
    struct OutdirPrecreator {
        std::vector<std::thread> ths;
        std::unique_ptr<std::atomic<uint32_t>[]> wave_done;
        std::vector<uint32_t> wave_counts;
        bool active = false;

        void start(int dir_fd, const std::vector<std::string>& rel_names, uint32_t batch_size, uint32_t nwaves) {
            if (dir_fd < 0 || rel_names.size() < 32 || nwaves == 0) return;
            active = true;
            wave_done.reset(new std::atomic<uint32_t>[nwaves]);
            wave_counts.resize(nwaves, 0);
            for (uint32_t w = 0; w < nwaves; w++) {
                wave_done[w].store(0, std::memory_order_relaxed);
                uint32_t ws = w * batch_size;
                uint32_t wc = (ws + batch_size <= rel_names.size()) ? batch_size : ((uint32_t)rel_names.size() - ws);
                wave_counts[w] = wc;
            }
            const unsigned nthr = 4;
            ths.reserve(nthr);
            for (unsigned t = 0; t < nthr; t++) {
                ths.emplace_back([this, dir_fd, &rel_names, batch_size, nwaves, t, nthr]() {
                    for (uint32_t w = 0; w < nwaves; w++) {
                        uint32_t ws = w * batch_size;
                        uint32_t wc = wave_counts[w];
                        uint32_t mine = 0;
                        for (uint32_t i = t; i < wc; i += nthr) {
                            int fd = ::openat(dir_fd, rel_names[ws + i].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                            if (fd >= 0) ::close(fd);
                            mine++;
                        }
                        if (mine > 0) wave_done[w].fetch_add(mine, std::memory_order_release);
                    }
                });
            }
        }
        bool wait_wave(uint32_t w) {
            if (!active || w >= wave_counts.size()) return false;
            uint32_t target = wave_counts[w];
            while (wave_done[w].load(std::memory_order_acquire) < target) {
                std::this_thread::yield();
            }
            return true;
        }
        void join_all() {
            for (auto& th : ths) if (th.joinable()) th.join();
            ths.clear();
            active = false;
        }
        ~OutdirPrecreator() { join_all(); }
    } precreator;
    if (!opt.out_dir.empty() && opt.emit_archive.empty() && out_dir_fd >= 0 && total_tus >= 32) {
        precreator.start(out_dir_fd, all_rel_names, batch_size, num_waves);
    }

    // Fast D2H host buffers:
    // - In daemon mode: persistent cudaMallocHost buffers stay hot -> 0ms alloc, 24.9 GB/s PCIe Gen4 D2H!
    // - On cold start: allocate mmap + MADV_HUGEPAGE + parallel pre-fault on a pure-CPU background thread!
    //   ZERO CUDA driver calls -> ZERO CUDA mutex contention with PCH/Decl -> 13 GB/s D2H (8-9ms vs 80ms)!
    uint8_t* h_pinned[2] = {nullptr, nullptr};
    size_t   h_pinned_cap = 0;
    bool     h_pinned_is_mmap = false;
    bool     h_pinned_registered = false;
    std::thread bg_pin_thr;
    bool bg_pin_started = false;
    std::thread bg_reg_thr;
    bool bg_reg_started = false;
    auto launch_bg_pin = [&]() {
        if (daemon || bg_pin_started) return;
        bg_pin_started = true;
        bool high_vram = (gpu_dev_info().vram_bytes >= (20ULL << 30));
        size_t cap_hi = high_vram ? (160ULL * 1024 * 1024) : (64ULL * 1024 * 1024);
        size_t est = (total_tus >= 32)
                         ? std::min(cap_hi, std::max<size_t>(16ULL * 1024 * 1024, (size_t)batch_size * 240ULL * 1024ULL))
                         : (8ULL * 1024 * 1024);
        h_pinned_cap = (est + 4095u) & ~size_t(4095u);
        h_pinned_is_mmap = true;
        int n_slots = (num_waves > 1) ? 2 : 1;
        bg_pin_thr = std::thread([&h_pinned, h_pinned_cap, n_slots]() {
            for (int s = 0; s < n_slots; s++) {
                void* p = ::mmap(nullptr, h_pinned_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p != MAP_FAILED) {
                    ::madvise(p, h_pinned_cap, MADV_HUGEPAGE);
                    // Pre-fault pages cleanly on background CPU threads (zero CUDA driver lock!)
                    uint8_t* bp = (uint8_t*)p;
                    size_t n_pages = (h_pinned_cap + 4095u) / 4096u;
                    global_vfs_pool().parallel_for(n_pages, [bp](size_t pg) {
                        bp[pg * 4096u] = 0;
                    }, 1024);
                    h_pinned[s] = bp;
                } else {
                    h_pinned[s] = nullptr;
                }
            }
        });
    };
    auto launch_bg_reg = [&]() {
        if (daemon || bg_reg_started || num_waves <= 1) return;
        launch_bg_pin();
        bg_reg_started = true;
        int n_slots = (num_waves > 1) ? 2 : 1;
        bg_reg_thr = std::thread([&, n_slots]() {
            if (bg_pin_thr.joinable()) bg_pin_thr.join();
            for (int s = 0; s < n_slots; s++) {
                if (h_pinned[s]) {
                    if (cudaHostRegister(h_pinned[s], h_pinned_cap, cudaHostRegisterDefault) == cudaSuccess) {
                        h_pinned_registered = true;
                    }
                }
            }
        });
    };
    if (daemon) {
        h_pinned[0] = daemon->h_pinned[0];
        h_pinned[1] = daemon->h_pinned[1];
        h_pinned_cap = daemon->h_pinned_cap;
    } else if (total_tus >= 16) {
        // Start pure-CPU THP pre-fault immediately (overlaps with PCH + PP -> 0ms critical path!)
        launch_bg_pin();
    }
    auto join_bg_pin = [&]() {
        if (bg_reg_thr.joinable()) bg_reg_thr.join();
        if (bg_pin_thr.joinable()) bg_pin_thr.join();
    };

    vfs.strict_pp = (opt.compile_flags & CF_AARCH64) != 0;
    vfs.diagnostic_color = opt.warnings.color;
    vfs.undef_severity = vfs.strict_pp && (opt.warnings.enabled & AW_UNDEF)
        ? ((opt.warnings.errors & AW_UNDEF) ? 2 : 1) : 0;
    vfs.trigraph_severity = vfs.strict_pp && (opt.warnings.enabled & AW_TRIGRAPHS)
        ? ((opt.warnings.errors & AW_TRIGRAPHS) ? 2 : 1) : 0;
    vfs.pragma_severity = vfs.strict_pp && (opt.warnings.enabled & AW_UNKNOWN_PRAGMA)
        ? ((opt.warnings.errors & AW_UNKNOWN_PRAGMA) ? 2 : 1) : 0;

    GpuPchContext local_pch_ctx;
    const GpuPchContext* active_pch = nullptr;
    double pch_build_ms = 0.0;
    if (enable_pch && !pch_plan.synth_fids.empty()) {
        if (daemon && (vfs_tier1_hit || have_tracking)) {
            bool pch_sig_match = daemon->cached_pch_valid &&
                                 daemon->cached_pch.num_pchs == pch_plan.synth_fids.size() &&
                                 daemon->cached_pch_sig_lo == cur_pch_sig_lo &&
                                 daemon->cached_pch_sig_hi == cur_pch_sig_hi;
            if (vfs_tier1_hit && pch_sig_match) {
                // Tier-1 HIT: VFS + Pass0 + C.pch_states + GpuPchContext ALL hot in VRAM -> 0.00ms!
                active_pch = &daemon->cached_pch;
                pch_build_ms = 0.0;
                if (getenv("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PCH] Daemon Tier-1 VRAM PCH cache HIT (%u PCHs, 0.00ms!)\n", active_pch->num_pchs);
                    fflush(stderr);
                }
            } else if (pch_sig_match) {
                // Tier-2 HIT (.c files edited, PCH headers unchanged!):
                // Reuse GpuPchContext (skip PCH Pass2/Lex/Idx/Decl!) and refresh Pass0 + PCH Pass1 states only!
                gpu_pp_refresh_pch_states(vfs, pch_plan.synth_fids, pch_build_ms);
                active_pch = &daemon->cached_pch;
                if (getenv("GPUCC_TRACE")) {
                    fprintf(stderr, "[TRACE-PCH] Daemon Tier-2 VRAM PCH cache HIT (%u PCHs, refresh=%.2fms!)\n",
                            active_pch->num_pchs, pch_build_ms);
                    fflush(stderr);
                }
            } else {
                if (daemon->cached_pch_valid) {
                    gpu_release_multi_pch(daemon->cached_pch);
                    daemon->cached_pch_valid = false;
                }
                gpu_build_multi_pch(vfs, pch_plan.synth_fids, opt.compile_flags, daemon->cached_pch, pch_build_ms, pch_plan.input_def_hashes, pch_plan.hdr_expands_priv);
                daemon->cached_pch_sig_lo = cur_pch_sig_lo;
                daemon->cached_pch_sig_hi = cur_pch_sig_hi;
                daemon->cached_pch_valid  = (daemon->cached_pch.num_pchs > 0);
                if (daemon->cached_pch_valid) active_pch = &daemon->cached_pch;
            }
        } else {
            gpu_build_multi_pch(vfs, pch_plan.synth_fids, opt.compile_flags, local_pch_ctx, pch_build_ms, pch_plan.input_def_hashes, pch_plan.hdr_expands_priv);
            if (local_pch_ctx.num_pchs > 0) active_pch = &local_pch_ctx;
        }
    }

    int8_t* d_tu_pch_id = nullptr;
    if (active_pch && active_pch->num_pchs > 0) {
        if (daemon) d_tu_pch_id = daemon->ensure_d_pch_id(batch_size);
        else CUDA_CHECK(cudaMalloc(&d_tu_pch_id, batch_size));
        if (getenv("GPUCC_TRACE")) {
            uint32_t nbad = 0, assigned = 0;
            for (uint8_t b : active_pch->bad_pchs) if (b) nbad++;
            for (int8_t p : pch_plan.tu_pch_id) if (p >= 0 && ((size_t)p >= active_pch->bad_pchs.size() || !active_pch->bad_pchs[(size_t)p])) assigned++;
            fprintf(stderr, "[TRACE-PCH-ASSIGN] num_pchs=%u bad_pchs=%u primary_assigned=%u/%u\n",
                    active_pch->num_pchs, nbad, assigned, total_tus);
        }
    }

    std::thread writer_thr;
    bool writer_err = false;
    double async_wait_ms = 0.0;

    TuDesc* d_tus = nullptr;
    if (daemon) d_tus = daemon->ensure_d_tus(batch_size);
    else CUDA_CHECK(cudaMalloc(&d_tus, sizeof(TuDesc) * batch_size));

    TokenStreamSoA local_ts{};
    TokenStreamSoA& ts = daemon ? daemon->ts : local_ts;

    struct WaveSlice { uint32_t start, count, orig_wave; };
    std::vector<WaveSlice> wave_slices;
    wave_slices.reserve(num_waves);
    for (uint32_t w = 0; w < num_waves; w++) {
        uint32_t ws = w * batch_size;
        uint32_t wc = (ws + batch_size <= total_tus) ? batch_size : (total_tus - ws);
        wave_slices.push_back({ws, wc, w});
    }
    const bool use_pch_waves = (active_pch && active_pch->num_pchs > 0);
    const uint32_t max_safe_wave_src = use_pch_waves ? 0x3F000000u : 0x7E000000u;

    bool do_trace = (getenv("GPUCC_TRACE") != nullptr);
    uint32_t emitted_waves = 0;
    for (size_t wi = 0; wi < wave_slices.size(); wi++) {
        auto tw_s0 = std::chrono::high_resolution_clock::now();
        uint32_t w_start = wave_slices[wi].start;
        uint32_t w_count = wave_slices[wi].count;
        uint32_t orig_w  = wave_slices[wi].orig_wave;
        uint32_t w       = emitted_waves;
        int slot = (num_waves > 1) ? (int)(emitted_waves & 1) : 0;

        std::vector<TuDesc> h_tus(w_count);
        for (uint32_t i = 0; i < w_count; i++) {
            uint32_t orig_idx = wave_order[w_start + i];
            memset(&h_tus[i], 0, sizeof(TuDesc));
            h_tus[i].tu_id = i;
            h_tus[i].vfs_file_id = all_tu_fids[orig_idx];
        }
        CUDA_CHECK(cudaMemcpy(d_tus, h_tus.data(), sizeof(TuDesc) * w_count, cudaMemcpyHostToDevice));
        if (d_tu_pch_id) {
            std::vector<int8_t> h_pch_ids(w_count);
            for (uint32_t i = 0; i < w_count; i++) {
                uint32_t orig_idx = wave_order[w_start + i];
                int8_t pid = pch_plan.tu_pch_id[orig_idx];
                if (pid >= 0 && (size_t)pid < active_pch->bad_pchs.size() && active_pch->bad_pchs[(size_t)pid]) {
                    pid = -1;
                    uint64_t best_b = 0;
                    uint32_t m = (orig_idx < pch_plan.tu_pch_mask.size()) ? pch_plan.tu_pch_mask[orig_idx] : 0u;
                    for (uint32_t p = 0; p < active_pch->num_pchs && p < 32u; ++p) {
                        if (!(m & (1u << p))) continue;
                        if (p < active_pch->bad_pchs.size() && active_pch->bad_pchs[p]) continue;
                        uint64_t pb = (p < pch_plan.pch_bytes.size()) ? pch_plan.pch_bytes[p] : 1u;
                        if (pb > best_b) { best_b = pb; pid = (int8_t)p; }
                    }
                }
                h_pch_ids[i] = pid;
            }
            CUDA_CHECK(cudaMemcpy(d_tu_pch_id, h_pch_ids.data(), w_count, cudaMemcpyHostToDevice));
        }
        auto tw_s1 = std::chrono::high_resolution_clock::now();

        CompileProfile wp{};
        std::vector<uint32_t> dependencies;
        vfs.strict_pp = (opt.compile_flags & CF_AARCH64) != 0;
        vfs.diagnostic_color = opt.warnings.color;
        vfs.undef_severity = vfs.strict_pp && (opt.warnings.enabled & AW_UNDEF)
            ? ((opt.warnings.errors & AW_UNDEF) ? 2 : 1) : 0;
        vfs.trigraph_severity = vfs.strict_pp && (opt.warnings.enabled & AW_TRIGRAPHS)
            ? ((opt.warnings.errors & AW_TRIGRAPHS) ? 2 : 1) : 0;
        vfs.pragma_severity = vfs.strict_pp && (opt.warnings.enabled & AW_UNKNOWN_PRAGMA)
            ? ((opt.warnings.errors & AW_UNKNOWN_PRAGMA) ? 2 : 1) : 0;
        bool check_pch = !opt.rust && vfs.strict_pp && (opt.warnings.enabled & AW_INVALID_PCH);
        bool frontend_ok = gpu_run_frontend(vfs, d_tus, w_count, ts, wp, d_tu_pch_id,
                                            (opt.deps || check_pch) ? &dependencies : nullptr,
                                            opt.preprocess_only || opt.data_asm,
                                            opt.rust ? FrontendLanguage::Rust :
                                            opt.cxx ? FrontendLanguage::Cxx : FrontendLanguage::C,
                                            bool(opt.compile_flags & CF_SHORT_WCHAR), opt.rust_cfg);
        if (frontend_ok && check_pch) frontend_ok = check_a64_pch(opt,vfs,dependencies,h_tus);
        if (opt.preprocess_only) {
            if (!frontend_ok || !ts.src_size) { writer_err = true; break; }
            // Gather appends one internal NUL sentinel per translation unit.
            std::vector<char> text(ts.src_size);
            CUDA_CHECK(cudaMemcpy(text.data(), ts.d_src, text.size(), cudaMemcpyDeviceToHost));
            if (text.back() != 0) { writer_err = true; break; }
            text.pop_back();
            if (!text.empty() && text.back() != '\n') text.push_back('\n');
            FILE* dest = opt.out_file.empty() || opt.out_file == "-" ? stdout : fopen(opt.out_file.c_str(), "wb");
            if (!dest) { perror("gpucc: preprocessor output"); writer_err = true; break; }
            bool ok = text.empty() || fwrite(text.data(), 1, text.size(), dest) == text.size();
            if ((dest == stdout ? fflush(dest) : fclose(dest)) || !ok) {
                perror("gpucc: preprocessor output");
                writer_err = true;
            }
            if (!writer_err && opt.deps)
                writer_err = !write_deps(opt, vfs, dependencies, h_tus, wave_order, all_out_paths, w_start);
            break;
        }
        if (frontend_ok && !opt.preprocess_only && !opt.data_asm && ts.src_size >= max_safe_wave_src) {
            if (w_count > 1u) {
                uint32_t half = w_count / 2u;
                wave_slices[wi].count = half;
                wave_slices.insert(wave_slices.begin() + (ptrdiff_t)(wi + 1),
                                   {w_start + half, w_count - half, orig_w});
                wi--; // re-run the smaller first half
                continue;
            }
            fprintf(stderr, "gpucc: TU %u preprocessed source (%u bytes) exceeds safe offset limit (%u bytes)\n",
                    w_start, ts.src_size, max_safe_wave_src);
            frontend_ok = false;
        }
        auto tw_s2 = std::chrono::high_resolution_clock::now();

        CompiledObjResult obj_out;
        auto layout = opt.layout;
        layout.files = vfs.d_files;
        layout.paths = vfs.d_paths;
        if (daemon) {
            obj_out.pinned_buf = h_pinned[slot];
            obj_out.pinned_cap = h_pinned_cap;
        } else {
            obj_out.start_bg_pin = [&]() { launch_bg_reg(); };
            obj_out.ensure_pinned_ready = [&, slot](uint8_t*& pbuf, size_t& pcap) {
                join_bg_pin();
                pbuf = h_pinned[slot];
                pcap = h_pinned[slot] ? h_pinned_cap : 0;
            };
            if (opt.arch != ARCH_D_IR_PIPELINE && num_waves > 1) {
                launch_bg_pin();
                join_bg_pin();
                obj_out.pinned_buf = h_pinned[slot];
                obj_out.pinned_cap = h_pinned[slot] ? h_pinned_cap : 0;
            }
        }

        std::vector<std::string> blobs;
        if (!frontend_ok) obj_out.failed = true;
        else if (opt.data_asm)
            obj_out.failed = !a64_data_asm::assemble(ts,obj_out,opt.inc_dirs,blobs);
        else switch (opt.arch) {
            case ARCH_A_TU_THREAD:   gpu_run_backend_arch_a(ts, d_tus, w_count, wp, obj_out); break;
            case ARCH_B_TU_WARP:     gpu_run_backend_arch_b(ts, d_tus, w_count, wp, obj_out); break;
            case ARCH_C_FUNC_DIRECT: gpu_run_backend_arch_c(ts, d_tus, w_count, wp, obj_out); break;
            case ARCH_D_IR_PIPELINE: gpu_run_backend_arch_d(ts, d_tus, w_count, wp, obj_out, opt.compile_flags,
                                                            (active_pch && active_pch->num_pchs) ? active_pch : nullptr, d_tu_pch_id, layout, opt.warnings,
                                                            suppressed_warnings(vfs,opt.warning_rules)); break;
        }
        auto tw_s3 = std::chrono::high_resolution_clock::now();

        double this_join_ms = 0.0;
        if (writer_thr.joinable()) {
            auto twj0 = std::chrono::high_resolution_clock::now();
            writer_thr.join();
            auto twj1 = std::chrono::high_resolution_clock::now();
            this_join_ms = std::chrono::duration<double, std::milli>(twj1 - twj0).count();
            async_wait_ms += this_join_ms;
        }
        if (obj_out.failed || (opt.deps &&
            !write_deps(opt, vfs, dependencies, h_tus, wave_order, all_out_paths, w_start, blobs))) {
            writer_err = true;
            break;
        }
        if (do_trace) {
            double h2d_ms = std::chrono::duration<double, std::milli>(tw_s1 - tw_s0).count();
            double fe_w   = std::chrono::duration<double, std::milli>(tw_s2 - tw_s1).count();
            double fe_g   = wp.gpu_preprocess_ms + wp.gpu_lex_dfa_ms + wp.gpu_lex_tok_ms + wp.gpu_struct_idx_ms;
            double be_w   = std::chrono::duration<double, std::milli>(tw_s3 - tw_s2).count();
            double be_g   = wp.gpu_decl_pass_ms + wp.gpu_func_sort_ms + wp.gpu_func_parse_ir_ms +
                            wp.gpu_ir_opt_regalloc_ms + wp.gpu_x86_lower_ms + wp.gpu_elf_build_ms + wp.d2h_ms;
            fprintf(stderr, "[TRACE-WAVE %u] tus=%u h2d=%.2fms | FE_wall=%.2f FE_gpu=%.2f (gap=%.2fms) | BE_wall=%.2f BE_gpu+d2h=%.2f (gap=%.2fms) | join=%.2fms\n",
                    w, w_count, h2d_ms, fe_w, fe_g, fe_w - fe_g, be_w, be_g, be_w - be_g, this_join_ms);
            fflush(stderr);
        }

        auto tw0 = std::chrono::high_resolution_clock::now();
        bool wave_precreated = precreator.wait_wave(orig_w);
        OutputSink sink;
        sink.dir_fd = (total_tus == 1 && !opt.out_file.empty()) ? -1 : out_dir_fd;
        sink.archive_path = opt.emit_archive;
        sink.paths.resize(w_count);
        sink.rel_names.resize(w_count);
        for (uint32_t i = 0; i < w_count; i++) {
            sink.paths[i] = all_out_paths[w_start + i];
            sink.rel_names[i] = all_rel_names[w_start + i];
        }
        bool append_ar = (emitted_waves > 0);
        emitted_waves++;

        if (obj_out.async_finalize_and_write) {
            auto fn = std::move(obj_out.async_finalize_and_write);
            if (num_waves > 1) {
                writer_thr = std::thread([fn = std::move(fn), sink = std::move(sink), append_ar, &writer_err]() {
                    if (!fn(sink, append_ar)) writer_err = true;
                });
            } else {
                if (!fn(sink, append_ar)) {
                    precreator.join_all();
                    join_bg_pin();
                    if (out_dir_fd >= 0) ::close(out_dir_fd);
                    return 1;
                }
            }
        } else {
            WriteJob job;
            bool used_pinned = (obj_out.pinned_buf && obj_out.total_bytes > 0 && obj_out.total_bytes <= obj_out.pinned_cap && obj_out.elf_buf.empty());
            if (used_pinned) {
                job.base_ptr = obj_out.pinned_buf;
            } else {
                job.fallback_buf = std::move(obj_out.elf_buf);
                job.base_ptr = job.fallback_buf.data();
            }
            job.tu_off  = std::move(obj_out.tu_off);
            job.tu_size = std::move(obj_out.tu_size);
            job.sink    = std::move(sink);
            job.append_archive = append_ar;
            job.precreated = wave_precreated;

            if (num_waves > 1) {
                writer_thr = std::thread([j = std::move(job), &writer_err]() {
                    write_all_parallel(j, writer_err);
                });
            } else {
                bool e1 = false;
                write_all_parallel(job, e1);
                if (e1) {
                    precreator.join_all();
                    join_bg_pin();
                    if (out_dir_fd >= 0) ::close(out_dir_fd);
                    return 1;
                }
            }
        }
        auto tw1 = std::chrono::high_resolution_clock::now();
        wp.host_write_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        tot.gpu_preprocess_ms      += wp.gpu_preprocess_ms;
        tot.gpu_lex_dfa_ms         += wp.gpu_lex_dfa_ms;
        tot.gpu_lex_tok_ms         += wp.gpu_lex_tok_ms;
        tot.gpu_struct_idx_ms      += wp.gpu_struct_idx_ms;
        tot.gpu_decl_pass_ms       += wp.gpu_decl_pass_ms;
        tot.gpu_func_sort_ms       += wp.gpu_func_sort_ms;
        tot.gpu_func_parse_ir_ms   += wp.gpu_func_parse_ir_ms;
        tot.gpu_ir_opt_regalloc_ms += wp.gpu_ir_opt_regalloc_ms;
        tot.gpu_x86_lower_ms       += wp.gpu_x86_lower_ms;
        tot.gpu_elf_build_ms       += wp.gpu_elf_build_ms;
        tot.d2h_ms                 += wp.d2h_ms;
        tot.host_write_ms          += wp.host_write_ms;
        tot.total_funcs            += wp.total_funcs;
        tot.total_tokens           += wp.total_tokens;
        tot.total_pp_bytes         += wp.total_pp_bytes;
        tot.total_code_bytes       += wp.total_code_bytes;
    }

    if (writer_thr.joinable()) {
        auto tw0 = std::chrono::high_resolution_clock::now();
        writer_thr.join();
        auto tw1 = std::chrono::high_resolution_clock::now();
        async_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    }
    precreator.join_all();
    if (out_dir_fd >= 0) ::close(out_dir_fd);
    tot.host_write_ms += async_wait_ms;
    if (writer_err) join_bg_pin();

    auto wall_t1 = std::chrono::high_resolution_clock::now();
    tot.total_wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();

    if (opt.profile && !writer_err) {
        double gpu_total = pch_build_ms + tot.gpu_preprocess_ms + tot.gpu_lex_dfa_ms + tot.gpu_lex_tok_ms +
                           tot.gpu_struct_idx_ms + tot.gpu_decl_pass_ms + tot.gpu_func_sort_ms +
                           tot.gpu_func_parse_ir_ms + tot.gpu_ir_opt_regalloc_ms +
                           tot.gpu_x86_lower_ms + tot.gpu_elf_build_ms;
        uint32_t npchs = active_pch ? active_pch->num_pchs : 0u;
        printf("[gpucc profile] Arch=%s TUs=%u Waves=%u Funcs=%u Tokens=%u PP=%.2fMB Code=%.1fKB%s%s\n",
               arch_name, tot.total_tus, num_waves, tot.total_funcs, tot.total_tokens,
               tot.total_pp_bytes / 1048576.0, tot.total_code_bytes / 1024.0,
               npchs ? " [Multi-PCH]" : "",
               daemon ? " [Daemon]" : "");
        if (opt.arch == ARCH_D_IR_PIPELINE) {
            if (npchs > 0) {
                printf("  HostVFS+H2D=%.2fms | PCH(%u)=%.2fms | PP=%.2fms | DFA=%.2fms | Tok=%.2fms | Idx=%.2fms | Decl=%.2fms | Sort=%.2fms | ParseIR=%.2fms | OptRA=%.2fms | Lower=%.2fms | ELF=%.2fms | D2H=%.2fms | Disk=%.2fms\n",
                       tot.host_vfs_ms, npchs, pch_build_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms, tot.gpu_lex_tok_ms,
                       tot.gpu_struct_idx_ms, tot.gpu_decl_pass_ms, tot.gpu_func_sort_ms,
                       tot.gpu_func_parse_ir_ms, tot.gpu_ir_opt_regalloc_ms, tot.gpu_x86_lower_ms,
                       tot.gpu_elf_build_ms, tot.d2h_ms, tot.host_write_ms);
            } else {
                printf("  HostVFS+H2D=%.2fms | PP=%.2fms | DFA=%.2fms | Tok=%.2fms | Idx=%.2fms | Decl=%.2fms | Sort=%.2fms | ParseIR=%.2fms | OptRA=%.2fms | Lower=%.2fms | ELF=%.2fms | D2H=%.2fms | Disk=%.2fms\n",
                       tot.host_vfs_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms, tot.gpu_lex_tok_ms,
                       tot.gpu_struct_idx_ms, tot.gpu_decl_pass_ms, tot.gpu_func_sort_ms,
                       tot.gpu_func_parse_ir_ms, tot.gpu_ir_opt_regalloc_ms, tot.gpu_x86_lower_ms,
                       tot.gpu_elf_build_ms, tot.d2h_ms, tot.host_write_ms);
            }
        } else {
            printf("  HostVFS+H2D=%.2fms | PP=%.2fms | DFA=%.2fms | Tok=%.2fms | Idx=%.2fms | Decl=%.2fms | Sort=%.2fms | Codegen=%.2fms | ELF=%.2fms | D2H=%.2fms | Disk=%.2fms\n",
                   tot.host_vfs_ms, tot.gpu_preprocess_ms, tot.gpu_lex_dfa_ms, tot.gpu_lex_tok_ms,
                   tot.gpu_struct_idx_ms, tot.gpu_decl_pass_ms, tot.gpu_func_sort_ms,
                   tot.gpu_func_parse_ir_ms, tot.gpu_elf_build_ms, tot.d2h_ms, tot.host_write_ms);
        }
        printf("  GPU_Total=%.2fms | Wall_Total=%.2fms\n", gpu_total, tot.total_wall_ms);
    }

    fflush(stdout);
    fflush(stderr);

    if (daemon) {
        // Release any non-cached local PCH; keep daemon->cached_pch, vfs_snap, VRAM pools, TokenStreamSoA, pinned buffers hot!
        if (local_pch_ctx.num_pchs > 0) gpu_release_multi_pch(local_pch_ctx);
        return writer_err ? 1 : 0;
    }

    // Fast teardown on cold start (skips ~100-170ms of CUDA context/pool teardown & C++ static destructors!)
    if (!getenv("GPUCC_CLEAN_EXIT")) {
        _exit(writer_err ? 1 : 0);
    }

    join_bg_pin();
    if (local_ts.d_src) cudaFree(local_ts.d_src);
    if (local_ts.d_kind) {
        cudaFree(local_ts.d_kind); cudaFree(local_ts.d_off); cudaFree(local_ts.d_len); cudaFree(local_ts.d_val);
        cudaFree(local_ts.d_flags); cudaFree(local_ts.d_match); cudaFree(local_ts.d_depth); cudaFree(local_ts.d_line);
    }
    if (d_tu_pch_id) cudaFree(d_tu_pch_id);
    gpu_release_multi_pch(local_pch_ctx);
    cudaFree(d_tus);
    if (h_pinned[0]) { if (h_pinned_registered) cudaHostUnregister(h_pinned[0]); if (h_pinned_is_mmap) ::munmap(h_pinned[0], h_pinned_cap); else cudaFreeHost(h_pinned[0]); }
    if (h_pinned[1]) { if (h_pinned_registered) cudaHostUnregister(h_pinned[1]); if (h_pinned_is_mmap) ::munmap(h_pinned[1], h_pinned_cap); else cudaFreeHost(h_pinned[1]); }
    gpu_arch_d_release_pool();
    gpu_frontend_release_cache();
    HostVfsBuilder::free_gpu(vfs);
    return writer_err ? 1 : 0;
}

// ============================================================
// Resident GPU Compiler Daemon & Ultra-Fast Unix-Socket Client
// Turns 400-570ms CUDA startup into <0.5ms IPC!
// ============================================================
static constexpr uint32_t DAEMON_MAGIC = 0x47505543u; // "GPUC"
static constexpr uint32_t DCMD_COMPILE = 1u;
static constexpr uint32_t DCMD_STOP    = 2u;

static std::string default_daemon_sock() {
    if (const char* e = getenv("GPUCC_DAEMON_SOCK")) {
        if (e[0]) return std::string(e);
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "/tmp/gpucc_daemon_%u.sock", (unsigned)getuid());
    return std::string(buf);
}

static bool write_all_fd(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, p + done, n - done);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        if (w == 0) return false;
        done += (size_t)w;
    }
    return true;
}

static bool read_all_fd(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::read(fd, p + done, n - done);
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

static void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    uint8_t t[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    b.insert(b.end(), t, t + 4);
}
static void write_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u32(b, (uint32_t)s.size());
    b.insert(b.end(), s.begin(), s.end());
}

static bool read_u32_fd(int fd, uint32_t& out) {
    uint8_t t[4];
    if (!read_all_fd(fd, t, 4)) return false;
    out = (uint32_t)t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16) | ((uint32_t)t[3] << 24);
    return true;
}
static bool read_str_fd(int fd, std::string& out) {
    uint32_t len = 0;
    if (!read_u32_fd(fd, len) || len > (64u << 20)) return false;
    out.resize(len);
    if (len > 0 && !read_all_fd(fd, &out[0], len)) return false;
    return true;
}

static int connect_daemon_sock(const std::string& sock_path) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) { ::close(fd); return -1; }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

static int run_daemon_client(int argc, char** argv, const std::string& sock_path, bool stop_cmd,
                             const std::string& expected_pid) {
    int fd = connect_daemon_sock(sock_path);
    if (!expected_pid.empty()) {
        // An audited client must never auto-start a replacement on a lost socket.
        struct ucred peer{};
        socklen_t size = sizeof(peer);
        if (fd < 0 || ::getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &size) ||
            size != sizeof(peer) || peer.pid <= 0 || std::to_string(peer.pid) != expected_pid) {
            if (fd >= 0) ::close(fd);
            fprintf(stderr, "gpucc --client: cannot connect to daemon with expected PID\n");
            return 1;
        }
    }
    if (fd < 0 && !stop_cmd) {
        // Auto-spawn detached resident daemon in background!
        char exe_path[4096];
        ssize_t el = ::readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
        if (el > 0) {
            exe_path[el] = '\0';
            pid_t pid = ::fork();
            if (pid == 0) {
                ::setsid();
                int devnull = ::open("/dev/null", O_RDWR);
                if (devnull >= 0) {
                    ::dup2(devnull, STDIN_FILENO);
                    ::dup2(devnull, STDOUT_FILENO);
                    ::dup2(devnull, STDERR_FILENO);
                    if (devnull > 2) ::close(devnull);
                }
                ::unsetenv("GPUCC_DAEMON");
                char* dargv[] = { exe_path, (char*)"--daemon", (char*)"--daemon-sock", (char*)sock_path.c_str(), nullptr };
                ::execv(exe_path, dargv);
                _exit(127);
            }
            // Wait up to 10s for daemon socket to come up
            for (int tries = 0; tries < 2000; tries++) {
                usleep(5000);
                fd = connect_daemon_sock(sock_path);
                if (fd >= 0) break;
            }
        }
    }
    if (fd < 0) {
        if (stop_cmd) return 0; // already stopped
        fprintf(stderr, "gpucc --client: cannot connect to daemon at %s\n", sock_path.c_str());
        return 1;
    }

    std::vector<uint8_t> req;
    req.reserve(1024);
    write_u32(req, DAEMON_MAGIC);
    write_u32(req, stop_cmd ? DCMD_STOP : DCMD_COMPILE);

    if (!stop_cmd) {
        char cwdbuf[4096];
        std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";
        write_str(req, cwd);

        static const char* ENV_KEYS[] = {
            "GPUCC_TRACE", "GPUCC_NO_PCH", "GPUCC_MAX_PCHS", "GPUCC_NO_COMP_PCH",
            "GPUCC_KEEP_ASM", "GPUCC_NO_INPROC_ASM", "GPUCC_NO_TAIL_SCHED", "GPUCC_DISK_THREADS"
        };
        std::vector<std::pair<std::string, std::string>> envs;
        for (const char* k : ENV_KEYS) {
            if (const char* v = getenv(k)) envs.emplace_back(k, v);
        }
        write_u32(req, (uint32_t)envs.size());
        for (const auto& kv : envs) { write_str(req, kv.first); write_str(req, kv.second); }

        write_u32(req, (uint32_t)argc);
        for (int i = 0; i < argc; i++) write_str(req, argv[i]);
    }

    if (!write_all_fd(fd, req.data(), req.size())) {
        ::close(fd);
        return 1;
    }

    uint32_t rc_u = 1;
    std::string out_s, err_s;
    if (!read_u32_fd(fd, rc_u) || !read_str_fd(fd, out_s) || !read_str_fd(fd, err_s)) {
        ::close(fd);
        return 1;
    }
    ::close(fd);
    if (!out_s.empty()) write_all_fd(STDOUT_FILENO, out_s.data(), out_s.size());
    if (!err_s.empty()) write_all_fd(STDERR_FILENO, err_s.data(), err_s.size());
    _exit((int)(int32_t)rc_u);
}

static int run_compile_and_link(const CliOpts& opt, DaemonState* daemon);

static int run_daemon_server(const std::string& sock_path) {
    signal(SIGPIPE, SIG_IGN);
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);

    DaemonState daemon;
    daemon.init_once();

    ::unlink(sock_path.c_str());
    int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) { perror("gpucc --daemon socket"); return 1; }
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) {
        fprintf(stderr, "gpucc --daemon: socket path too long\n");
        ::close(srv);
        return 1;
    }
    memcpy(addr.sun_path, sock_path.c_str(), sock_path.size() + 1);
    if (::bind(srv, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        perror("gpucc --daemon bind");
        ::close(srv);
        return 1;
    }
    if (::listen(srv, 64) != 0) {
        perror("gpucc --daemon listen");
        ::close(srv);
        return 1;
    }

    int orig_out = ::dup(STDOUT_FILENO);
    int orig_err = ::dup(STDERR_FILENO);
    int mf_out = (int)::syscall(SYS_memfd_create, "gpucc_out", 0);
    int mf_err = (int)::syscall(SYS_memfd_create, "gpucc_err", 0);

    static const char* ENV_KEYS[] = {
        "GPUCC_TRACE", "GPUCC_NO_PCH", "GPUCC_MAX_PCHS", "GPUCC_NO_COMP_PCH",
        "GPUCC_KEEP_ASM", "GPUCC_NO_INPROC_ASM", "GPUCC_NO_TAIL_SCHED", "GPUCC_DISK_THREADS"
    };

    while (true) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        uint32_t magic = 0, cmd = 0;
        if (!read_u32_fd(cfd, magic) || magic != DAEMON_MAGIC || !read_u32_fd(cfd, cmd)) {
            ::close(cfd);
            continue;
        }
        if (cmd == DCMD_STOP) {
            std::vector<uint8_t> resp;
            write_u32(resp, 0);
            write_str(resp, "");
            write_str(resp, "");
            write_all_fd(cfd, resp.data(), resp.size());
            ::close(cfd);
            break;
        }
        if (cmd != DCMD_COMPILE) { ::close(cfd); continue; }

        std::string cwd;
        uint32_t nenv = 0, rargc = 0;
        if (!read_str_fd(cfd, cwd) || !read_u32_fd(cfd, nenv)) { ::close(cfd); continue; }
        std::vector<std::pair<std::string, std::string>> envs(nenv);
        bool ok = true;
        for (uint32_t i = 0; i < nenv && ok; i++) ok = read_str_fd(cfd, envs[i].first) && read_str_fd(cfd, envs[i].second);
        if (ok) ok = read_u32_fd(cfd, rargc);
        std::vector<std::string> args(rargc);
        for (uint32_t i = 0; i < rargc && ok; i++) ok = read_str_fd(cfd, args[i]);
        if (!ok) { ::close(cfd); continue; }

        // Apply client env & cwd
        for (const char* k : ENV_KEYS) ::unsetenv(k);
        for (const auto& kv : envs) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        if (!cwd.empty()) { int cr = ::chdir(cwd.c_str()); (void)cr; }

        // Capture stdout & stderr into persistent zero-deadlock in-RAM memfds (zero memfd_create per call!)
        if (::ftruncate(mf_out, 0) != 0) {}
        ::lseek(mf_out, 0, SEEK_SET);
        if (::ftruncate(mf_err, 0) != 0) {}
        ::lseek(mf_err, 0, SEEK_SET);
        fflush(stdout); fflush(stderr);
        ::dup2(mf_out, STDOUT_FILENO);
        if (!getenv("GPUCC_DAEMON_DEBUG")) ::dup2(mf_err, STDERR_FILENO);

        std::vector<char*> cargv(rargc);
        for (uint32_t i = 0; i < rargc; i++) cargv[i] = &args[i][0];
        CliOpts opt;
        int rc = 1;
        if (!parse_cli_opts((int)rargc, cargv.data(), opt)) {
            print_usage(opt.show_help ? stdout : stderr);
            rc = opt.show_help ? 0 : 1;
        } else {
            rc = run_compile_and_link(opt, &daemon);
        }

        fflush(stdout); fflush(stderr);
        ::dup2(orig_out, STDOUT_FILENO);
        ::dup2(orig_err, STDERR_FILENO);

        auto read_memfd = [](int mfd) -> std::string {
            off_t sz = ::lseek(mfd, 0, SEEK_END);
            std::string s;
            if (sz > 0) {
                s.resize((size_t)sz);
                ::lseek(mfd, 0, SEEK_SET);
                read_all_fd(mfd, &s[0], (size_t)sz);
            }
            return s;
        };
        std::string out_s = read_memfd(mf_out);
        std::string err_s = read_memfd(mf_err);

        std::vector<uint8_t> resp;
        resp.reserve(16 + out_s.size() + err_s.size());
        write_u32(resp, (uint32_t)(int32_t)rc);
        write_str(resp, out_s);
        write_str(resp, err_s);
        write_all_fd(cfd, resp.data(), resp.size());
        ::close(cfd);
    }

    ::close(srv);
    ::unlink(sock_path.c_str());
    _exit(0);
}

static int run_compile_and_link(const CliOpts& opt, DaemonState* daemon) {
    bool auto_link = !opt.compile_only && opt.out_dir.empty() && opt.emit_archive.empty() &&
                     !has_suffix(opt.out_file, ".o");
    if (!auto_link) {
        return run_compile(opt, daemon);
    }

    static std::atomic<uint64_t> link_seq{0};
    std::string tmp_dir = "/tmp/gpucc_link_" + std::to_string(::getpid()) + "_" +
                          std::to_string(link_seq.fetch_add(1, std::memory_order_relaxed));
    CliOpts comp_opt = opt;
    comp_opt.compile_only = true;
    comp_opt.out_file.clear();
    comp_opt.out_dir = tmp_dir;

    // Prevent run_compile from calling _exit(0) before we invoke the linker
    bool had_clean_exit = (getenv("GPUCC_CLEAN_EXIT") != nullptr);
    if (!daemon && !had_clean_exit) setenv("GPUCC_CLEAN_EXIT", "1", 1);
    int rc = run_compile(comp_opt, daemon);
    if (!daemon && !had_clean_exit) unsetenv("GPUCC_CLEAN_EXIT");

    if (rc == 0) {
        std::unordered_map<std::string, int> stem_counts;
        for (const auto& p : comp_opt.inputs) stem_counts[fast_stem(p)]++;
        std::vector<std::string> objs;
        objs.reserve(comp_opt.inputs.size());
        for (uint32_t i = 0; i < (uint32_t)comp_opt.inputs.size(); i++) {
            std::string full, rel;
            make_obj_names(comp_opt.inputs[i], tmp_dir, i, stem_counts[fast_stem(comp_opt.inputs[i])] > 1, full, rel);
            objs.push_back(std::move(full));
        }

        std::string exe_out = opt.out_file.empty() ? "a.out" : opt.out_file;
        const char* linker = "cc";
#if !defined(__aarch64__)
        if (opt.compile_flags & CF_AARCH64) linker = "aarch64-linux-gnu-gcc";
#endif
        std::vector<std::string> args = { linker };
        for (const auto& o : objs) args.push_back(o);
        for (const auto& li : opt.link_inputs) args.push_back(li);
        args.push_back("-o");
        args.push_back(exe_out);
        for (const auto& lf : opt.link_flags) args.push_back(lf);

        std::vector<char*> argv_c;
        argv_c.reserve(args.size() + 1);
        for (auto& s : args) argv_c.push_back(&s[0]);
        argv_c.push_back(nullptr);

        pid_t pid = ::fork();
        if (pid == 0) {
            ::execvp(argv_c[0], argv_c.data());
            perror(argv_c[0]);
            _exit(127);
        } else if (pid > 0) {
            int status = 0;
            ::waitpid(pid, &status, 0);
            rc = (WIFEXITED(status)) ? WEXITSTATUS(status) : 1;
        } else {
            perror("gpucc: fork failed");
            rc = 1;
        }
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    if (!daemon && !had_clean_exit) _exit(rc);
    return rc;
}

int main(int argc, char** argv) {
    // Check daemon / client / stop mode BEFORE any CUDA initialization (client takes <0.5ms!)
    bool is_daemon = false, is_client = false, is_stop = false;
    std::string sock_path = default_daemon_sock(), expected_pid;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--daemon") is_daemon = true;
        else if (a == "--client") is_client = true;
        else if (a == "--daemon-stop") is_stop = true;
        else if (a.rfind("--daemon-pid=", 0) == 0) {
            if (!expected_pid.empty() || a.size() == 13 || a.find_first_not_of("0123456789", 13) != std::string::npos) {
                fprintf(stderr, "gpucc: expected one numeric daemon PID\n");
                return 1;
            }
            expected_pid = a.substr(13);
        }
        else if (a == "--daemon-sock" && i + 1 < argc) sock_path = argv[++i];
    }
    if (!is_daemon && !is_stop && !is_client) {
        const char* env_d = getenv("GPUCC_DAEMON");
        if (env_d && env_d[0] && env_d[0] != '0') is_client = true;
    }

    if (!expected_pid.empty() && !is_stop && !is_client) {
        fprintf(stderr, "gpucc: --daemon-pid requires --client or --daemon-stop\n");
        return 1;
    }
    if (is_stop)   return run_daemon_client(argc, argv, sock_path, true, expected_pid);
    if (is_client) return run_daemon_client(argc, argv, sock_path, false, expected_pid);
    if (is_daemon) return run_daemon_server(sock_path);

    // Enable lazy CUDA module loading BEFORE first CUDA runtime call!
    setenv("CUDA_MODULE_LOADING", "LAZY", 0);

    CliOpts opt;
    if (!parse_cli_opts(argc, argv, opt)) {
        print_usage(opt.show_help ? stdout : stderr);
        return opt.show_help ? 0 : 1;
    }

    return run_compile_and_link(opt, nullptr);
}
