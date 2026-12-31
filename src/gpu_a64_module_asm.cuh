#pragma once
#include "gpu_a64_alt_parse.cuh"
#include "gpu_a64_system.cuh"

// File-scope AArch64 data assembly. The declaration pass owns the TU while
// parsing. A failed statement invalidates the entire TU, including any records
// already emitted by earlier directives in the same string.
struct A64ModuleAsm {
    TuEnv& env;
    const char* src;
    const char* text;
    unsigned len, p;

    __device__ bool space() {
        unsigned start=p;
        while (p<len && (text[p]==' ' || text[p]=='\t' || text[p]=='\r')) ++p;
        return p!=start;
    }
    __device__ bool end_statement() {
        space();
        if (p==len) return true;
        if (text[p]!='\n' && text[p]!=';') return false;
        do { ++p; space(); } while (p<len && (text[p]=='\n' || text[p]==';'));
        return true;
    }
    __device__ bool take(const char* word) {
        unsigned i=p;
        for (; *word; ++word)
            if (i>=len || text[i++]!=*word) return false;
        p=i;
        return true;
    }
    __device__ bool quoted(unsigned& start, unsigned& size) {
        if (!take("\"")) return false;
        start=p;
        while (p<len && text[p]!='"') {
            if (text[p]=='\\' || (unsigned char)text[p]<32) return false;
            ++p;
        }
        size=p-start;
        return take("\"");
    }
    __device__ bool byte_value(unsigned& value) {
        unsigned base=(take("0x") || take("0X")) ? 16 : 10;
        unsigned start=p;
        value=0;
        while (p<len) {
            char c=text[p];
            unsigned d=c>='0' && c<='9' ? c-'0' :
                       c>='A' && c<='F' ? c-'A'+10 :
                       c>='a' && c<='f' ? c-'a'+10 : 16;
            if (d>=base) break;
            if (base==10 && p!=start && text[start]=='0') return false;
            value=value*base+d;
            if (value>255) return false;
            ++p;
        }
        return p!=start;
    }
    __device__ unsigned save(unsigned start, unsigned size) {
        unsigned off=tu_alloc_synth(env,size+1);
        if (off==UINT32_MAX) return off;
        for (unsigned i=0; i<size; ++i) env.synth_names[off+i]=text[start+i];
        env.synth_names[off+size]=0;
        return off | 0x80000000u;
    }
    __device__ int symbol(unsigned section) {
        if (p>=len || !is_ident_start_ch((unsigned char)text[p])) return -1;
        unsigned start=p++;
        while (p<len && (is_ident_cont_ch((unsigned char)text[p]) || text[p]=='.')) ++p;
        unsigned size=p-start;
        uint64_t hash=fnv1a_hash(text+start,size);
        int id=tu_find_sym(env,src,env.sym_hash,hash,text+start,size);
        if (id>=0) {
            const auto& s=env.syms[id];
            if (section || (s.kind!=SYM_VAR && s.kind!=SYM_FUNC) || s.is_tls || s.asm_name_len) return -1;
            return id;
        }
        SymRec s{};
        s.name_hash=hash;
        s.name_off=save(start,size);
        if (s.name_off==UINT32_MAX) return -1;
        s.name_len=size;
        s.kind=SYM_VAR;
        s.type_id=TID_U8;
        s.linkage=section ? LINK_STATIC : LINK_EXTERN;
        s.section=section;
        s.is_defined=s.retain_object=section!=0;
        return tu_add_sym(env,env.sym_hash,s);
    }
    __device__ bool section_name(unsigned& start, unsigned& size) {
        if (quoted(start, size)) return size != 0;
        start = p;
        while (p < len) {
            char c = text[p];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',' || c == ';' || c == '"') break;
            if ((unsigned char)c < 32) return false;
            ++p;
        }
        size = p - start;
        return size != 0;
    }
    __device__ bool is_safe_custom_sec(unsigned start, unsigned size, bool allow_exec_dot_text) const {
        if (!size) return false;
        const char* s = text + start;
        auto eq = [&](const char* lit) { return dev_streq_cstr(s, size, lit); };
        auto pfx = [&](const char* lit, unsigned n) { return size >= n && dev_streq_cstr(s, n, lit); };
        if (s[0] != '.') return is_ident_start_ch((unsigned char)s[0]);
        if (eq(".text")) return allow_exec_dot_text;
        if (eq(".rodata") || eq(".data") || eq(".bss") || eq(".symtab") || eq(".strtab") ||
            eq(".shstrtab") || eq(".note.GNU-stack") || eq(".altinstructions") || eq(".eh_frame") ||
            eq(".init_array") || eq(".fini_array") || eq(".tdata") || eq(".tbss"))
            return false;
        if (pfx(".rela", 5) || pfx(".rel.", 5) || pfx(".debug_", 7) ||
            pfx(".text.", 6) || pfx(".rodata.", 8) || pfx(".data.", 6) || pfx(".bss.", 5))
            return false;
        return size >= 2 && is_ident_start_ch((unsigned char)s[1]);
    }
    __device__ bool has_label_ahead() const {
        unsigned q = p;
        if (q >= len || !is_ident_start_ch((unsigned char)text[q])) return false;
        ++q;
        while (q < len && (is_ident_cont_ch((unsigned char)text[q]) || text[q] == '.')) ++q;
        while (q < len && (text[q] == ' ' || text[q] == '\t' || text[q] == '\r')) ++q;
        return q < len && text[q] == ':';
    }
    __device__ bool take_kw(const char* word) {
        unsigned save = p;
        if (!take(word)) return false;
        if (p < len && (is_ident_cont_ch((unsigned char)text[p]) || text[p] == '.')) {
            p = save;
            return false;
        }
        return true;
    }
    __device__ int lookup_or_extern_sym(const char* s, unsigned n) {
        if (!n || !is_ident_start_ch((unsigned char)s[0])) return -1;
        for (unsigned i = 1; i < n; ++i)
            if (!is_ident_cont_ch((unsigned char)s[i]) && s[i] != '.') return -1;
        uint64_t hash = fnv1a_hash(s, n);
        int id = tu_find_sym(env, src, env.sym_hash, hash, s, n);
        if (id >= 0) {
            const auto& sym = env.syms[id];
            if ((sym.kind != SYM_VAR && sym.kind != SYM_FUNC) || sym.is_tls || sym.asm_name_len) return -1;
            return id;
        }
        unsigned off = tu_alloc_synth(env, n + 1);
        if (off == UINT32_MAX) return -1;
        for (unsigned i = 0; i < n; ++i) env.synth_names[off + i] = s[i];
        env.synth_names[off + n] = 0;
        SymRec sym{};
        sym.name_hash = hash;
        sym.name_off = off | 0x80000000u;
        sym.name_len = n;
        sym.kind = SYM_VAR;
        sym.type_id = TID_U8;
        sym.linkage = LINK_EXTERN;
        sym.section = SEC_UNDEF;
        sym.is_defined = 0;
        sym.retain_object = 0;
        return tu_add_sym(env, env.sym_hash, sym);
    }
    __device__ bool record(uint16_t section, unsigned align, bool strings) {
        if (!env.cdata_items || env.num_cdata_items>=env.max_cdata_items) return false;
        int label = -1;
        if (has_label_ahead()) {
            label = symbol(section);
            space();
            if (label<0 || !take(":")) return false;
            end_statement(); // A directive can also follow ':' on the same line.
        } else if (strings) {
            return false;
        }
        if (take_kw(".asciz")) {
            unsigned start=0, size=0;
            if (!space() || !quoted(start,size) || !end_statement()) return false;
            ++size;
            unsigned off=tu_alloc_data(env,size,align);
            if (env.storage_exhausted) return false;
            for (unsigned i=0; i+1<size; ++i) env.data[off+i]=(uint8_t)text[start+i];
            env.data[off+size-1]=0;
            if (label>=0) env.syms[label].val=off;
            env.cdata_items[env.num_cdata_items++] = CustomDataItem{
                label>=0 ? (unsigned)label : UINT32_MAX,off,size,align,0,(uint16_t)(section-SEC_FIRST_CUSTOM),{0,0}};
            return true;
        }
        if (strings) return false;

        uint8_t buf[256];
        unsigned size=0, first=env.num_data_relocs;
        while (p < len) {
            unsigned width = 0;
            bool is_zero = false;
            if (take_kw(".byte")) width = 1;
            else if (take_kw(".short") || take_kw(".hword") || take_kw(".2byte")) width = 2;
            else if (take_kw(".long") || take_kw(".word") || take_kw(".4byte")) width = 4;
            else if (take_kw(".quad") || take_kw(".8byte")) width = 8;
            else if (take_kw(".zero")) is_zero = true;
            else break;

            if (!space()) return false;
            if (is_zero) {
                unsigned es = p;
                while (p < len && text[p] != '\n' && text[p] != ';') ++p;
                const char* expr = text + es;
                unsigned en = p - es;
                a64_trim_span(expr, en);
                uint64_t cnt = 0;
                if (!end_statement() || !en || !a64_eval_u64_expr(expr, en, cnt) || cnt == 0 || cnt > sizeof(buf) - size)
                    return false;
                for (unsigned k = 0; k < (unsigned)cnt; ++k) buf[size++] = 0;
                continue;
            }

            // Comma-separated expressions / PC32 / ABS64 relocs on this directive line.
            bool any_item = false;
            while (true) {
                space();
                unsigned es = p;
                int pd = 0;
                while (p < len && text[p] != '\n' && text[p] != ';') {
                    if (text[p] == '(') ++pd;
                    else if (text[p] == ')') { if (pd > 0) --pd; }
                    else if (text[p] == ',' && pd == 0) break;
                    ++p;
                }
                const char* expr = text + es;
                unsigned en = p - es;
                a64_trim_span(expr, en);
                if (!en || width > sizeof(buf) - size) return false;
                any_item = true;

                bool emitted_reloc = false;
                if (width == 4 && is_ident_start_ch((unsigned char)expr[0])) {
                    unsigned k = 1;
                    while (k < en && (is_ident_cont_ch((unsigned char)expr[k]) || expr[k] == '.')) ++k;
                    unsigned sym_len = k;
                    while (k < en && (expr[k] == ' ' || expr[k] == '\t')) ++k;
                    if (k < en && expr[k] == '-') {
                        ++k;
                        while (k < en && (expr[k] == ' ' || expr[k] == '\t')) ++k;
                        if (k + 1 == en && expr[k] == '.') {
                            if (env.num_data_relocs >= env.max_data_relocs) return false;
                            int target = lookup_or_extern_sym(expr, sym_len);
                            if (target < 0) return false;
                            env.data_relocs[env.num_data_relocs++] =
                                RelocRec{size, (unsigned)target, 0, R_X86_64_PC32, REL_SYM, section, 0};
                            env.syms[target].is_referenced |= 4u;
                            for (unsigned b = 0; b < 4; ++b) buf[size++] = 0;
                            emitted_reloc = true;
                        }
                    }
                } else if (width == 8 && is_ident_start_ch((unsigned char)expr[0])) {
                    unsigned k = 1;
                    while (k < en && (is_ident_cont_ch((unsigned char)expr[k]) || expr[k] == '.')) ++k;
                    if (k == en) {
                        if (env.num_data_relocs >= env.max_data_relocs) return false;
                        int target = lookup_or_extern_sym(expr, en);
                        if (target < 0) return false;
                        env.data_relocs[env.num_data_relocs++] =
                            RelocRec{size, (unsigned)target, 0, R_X86_64_64, REL_SYM, section, 0};
                        env.syms[target].is_referenced |= 4u;
                        for (unsigned b = 0; b < 8; ++b) buf[size++] = 0;
                        emitted_reloc = true;
                    }
                }
                if (!emitted_reloc) {
                    uint64_t val = 0;
                    if (!a64_eval_u64_expr(expr, en, val, width != 1)) return false;
                    if (width == 1 && val > 0xffULL && val < 0xffffffffffffff80ULL) return false;
                    if (width == 2 && val > 0xffffULL && val < 0xffffffffffff8000ULL) return false;
                    if (width == 4 && val > 0xffffffffULL && val < 0xffffffff80000000ULL) return false;
                    for (unsigned b = 0; b < width; ++b) buf[size++] = (uint8_t)((val >> (8u * b)) & 0xFFu);
                }
                if (p < len && text[p] == ',') { ++p; continue; }
                break;
            }
            if (!any_item || !end_statement()) return false;
            if (has_label_ahead()) break;
        }
        if (!size) return false;
        unsigned off=tu_alloc_data(env,size,align);
        if (env.storage_exhausted) return false;
        for (unsigned i=0; i<size; ++i) env.data[off+i]=buf[i];
        for (unsigned i=first; i<env.num_data_relocs; ++i) env.data_relocs[i].offset+=off;
        if (label>=0) env.syms[label].val=off;
        env.cdata_items[env.num_cdata_items++] = CustomDataItem{
            label>=0 ? (unsigned)label : UINT32_MAX,off,size,align,0,(uint16_t)(section-SEC_FIRST_CUSTOM),{0,0}};
        return true;
    }
    __device__ bool parse_btf_ids() {
        space();
        if (!take(".BTF_ids")) return false;
        space();
        if (!take(",")) return false;
        space();
        if (!take("\"a\"")) return false;
        if (!end_statement()) return false;

        uint16_t section = 0;
        if (env.custom_secs) {
            uint64_t btf_h = fnv1a_hash(".BTF_ids", 8);
            for (uint32_t i = 0; i < env.num_custom_secs; ++i) {
                if (env.custom_secs[i].name_hash == btf_h && env.custom_secs[i].name_len == 8 &&
                    dev_streq_cstr(tu_str_ptr(env, src, env.custom_secs[i].name_off), 8, ".BTF_ids")) {
                    section = (uint16_t)(SEC_FIRST_CUSTOM + i);
                    break;
                }
            }
        }
        if (section < SEC_FIRST_CUSTOM) {
            const char* btf_sec = ".BTF_ids";
            unsigned soff = tu_alloc_synth(env, 9);
            if (soff == UINT32_MAX) return false;
            for (unsigned i = 0; i < 9; ++i) env.synth_names[soff + i] = btf_sec[i];
            section = tu_get_or_add_custom_sec(env, src, soff | 0x80000000u, 8, false, true, false, 4, false, false);
        }
        if (section < SEC_FIRST_CUSTOM) return false;
        uint16_t cidx = (uint16_t)(section - SEC_FIRST_CUSTOM);

        auto read_ident = [&](unsigned& start, unsigned& size) -> bool {
            space();
            if (p >= len || !is_ident_start_ch((unsigned char)text[p])) return false;
            start = p++;
            while (p < len && (is_ident_cont_ch((unsigned char)text[p]) || text[p] == '.')) ++p;
            size = p - start;
            return true;
        };
        auto find_or_define_btf_sym = [&](unsigned start, unsigned size, bool is_global, uint32_t elf_sz, bool define_now) -> int {
            uint64_t h = fnv1a_hash(text + start, size);
            int id = tu_find_sym(env, src, env.sym_hash, h, text + start, size);
            if (id >= 0) {
                SymRec& s = env.syms[id];
                if (s.kind != SYM_VAR || s.is_tls || s.asm_name_len) return -1;
                if (define_now) {
                    if (s.is_defined) return -1; // reject duplicate definition
                    s.section = section;
                    s.linkage = is_global ? LINK_GLOBAL : LINK_STATIC;
                    s.is_defined = 1;
                    s.retain_object = 1;
                    if (elf_sz) {
                        s.elf_size = elf_sz;
                        if (s.type_id == TID_VOID) s.type_id = TID_U32;
                    }
                }
                return id;
            }
            SymRec s{};
            s.name_hash = h;
            s.name_off = save(start, size);
            if (s.name_off == UINT32_MAX) return -1;
            s.name_len = size;
            s.kind = SYM_VAR;
            s.type_id = elf_sz ? TID_U32 : TID_VOID;
            s.elf_size = elf_sz;
            s.linkage = is_global ? LINK_GLOBAL : LINK_STATIC;
            s.section = define_now ? section : SEC_UNDEF;
            s.is_defined = define_now ? 1 : 0;
            s.retain_object = define_now ? 1 : 0;
            return tu_add_sym(env, env.sym_hash, s);
        };

        bool sym_is_global = false;
        unsigned decl_s = 0, decl_n = 0;
        unsigned size_s = 0, size_n = 0;
        uint32_t decl_size = 0;
        int label_sid = -1;
        unsigned label_s = 0, label_n = 0;
        bool seen_label = false;
        uint8_t payload[16];
        unsigned payload_len = 0;

        bool saw_pop = false;
        while (p < len) {
            if (take(".popsection")) { saw_pop = true; break; }
            bool is_loc = take(".local");
            if (is_loc || take(".globl") || take(".global")) {
                unsigned ns = 0, nn = 0;
                if (!space() || !read_ident(ns, nn) || !end_statement()) return false;
                decl_s = ns; decl_n = nn; sym_is_global = !is_loc;
                continue;
            }
            if (take(".type")) {
                unsigned ns = 0, nn = 0;
                if (!space() || !read_ident(ns, nn)) return false;
                space();
                if (!take(",")) return false;
                space();
                if (!take("STT_OBJECT") && !take("@object") && !take("%object")) return false;
                if (!end_statement()) return false;
                continue;
            }
            if (take(".size")) {
                unsigned ns = 0, nn = 0;
                if (!space() || !read_ident(ns, nn)) return false;
                space();
                if (!take(",")) return false;
                space();
                unsigned es = p;
                while (p < len && text[p] != '\n' && text[p] != ';') ++p;
                const char* expr = text + es;
                unsigned en = p - es;
                a64_trim_span(expr, en);
                if (!end_statement() || !en) return false;
                if (en >= 2 && expr[0] == '.' && expr[1] == '-') {
                    const char* bn = expr + 2;
                    unsigned bnl = en - 2;
                    a64_trim_span(bn, bnl);
                    if (!bnl) return false;
                    int target_sid = tu_find_sym(env, src, env.sym_hash, fnv1a_hash(text + ns, nn), text + ns, nn);
                    int base_sid = tu_find_sym(env, src, env.sym_hash, fnv1a_hash(bn, bnl), bn, bnl);
                    if (target_sid < 0 || base_sid < 0) return false;
                    if (env.syms[target_sid].section != section || env.syms[base_sid].section != section) return false;
                    uint32_t cur_off = 0, base_off = UINT32_MAX;
                    uint32_t ncd = env.num_cdata_items <= env.max_cdata_items ? env.num_cdata_items : env.max_cdata_items;
                    for (uint32_t i = 0; i < ncd; ++i) {
                        const CustomDataItem& it = env.cdata_items[i];
                        if (it.sec_idx != cidx) continue;
                        uint32_t al = it.align ? it.align : 1u;
                        cur_off = (cur_off + al - 1u) & ~(al - 1u);
                        if (it.sym_id == (uint32_t)base_sid && base_off == UINT32_MAX) base_off = cur_off;
                        cur_off += it.size;
                    }
                    if (seen_label || payload_len > 0) {
                        cur_off = (cur_off + 3u) & ~3u;
                        if (seen_label && label_sid == base_sid && base_off == UINT32_MAX) base_off = cur_off;
                        cur_off += payload_len;
                    }
                    if (base_off == UINT32_MAX) return false;
                    env.syms[target_sid].elf_size = cur_off - base_off;
                } else {
                    uint32_t sv = 0;
                    if (!a64_eval_u32_expr(expr, en, sv)) return false;
                    if (seen_label) {
                        if (label_sid < 0 || nn != label_n || !dev_streq(text + ns, nn, text + label_s, label_n))
                            return false;
                        env.syms[label_sid].elf_size = sv;
                    } else {
                        size_s = ns; size_n = nn; decl_size = sv;
                    }
                }
                continue;
            }
            if (take(".zero")) {
                if (!space()) return false;
                unsigned es = p;
                while (p < len && text[p] != '\n' && text[p] != ';') ++p;
                const char* expr = text + es;
                unsigned en = p - es;
                a64_trim_span(expr, en);
                uint32_t cnt = 0;
                if (!end_statement() || !en || !a64_eval_u32_expr(expr, en, cnt) || cnt == 0 || cnt > sizeof(payload) - payload_len)
                    return false;
                for (uint32_t i = 0; i < cnt; ++i) payload[payload_len++] = 0;
                continue;
            }
            if (take(".long") || take(".word")) {
                if (!space()) return false;
                unsigned es = p;
                while (p < len && text[p] != '\n' && text[p] != ';') ++p;
                const char* expr = text + es;
                unsigned en = p - es;
                a64_trim_span(expr, en);
                uint32_t val = 0;
                if (!end_statement() || !en || !a64_eval_u32_expr(expr, en, val) || 4u > sizeof(payload) - payload_len)
                    return false;
                payload[payload_len++] = (uint8_t)(val & 0xFFu);
                payload[payload_len++] = (uint8_t)((val >> 8) & 0xFFu);
                payload[payload_len++] = (uint8_t)((val >> 16) & 0xFFu);
                payload[payload_len++] = (uint8_t)((val >> 24) & 0xFFu);
                continue;
            }
            // Label definition `<sym>:`
            unsigned ls = 0, ln = 0;
            if (seen_label || !read_ident(ls, ln)) return false;
            space();
            if (!take(":")) return false;
            end_statement();
            bool is_glb = (decl_n == ln && dev_streq(text + decl_s, decl_n, text + ls, ln)) ? sym_is_global : false;
            uint32_t eff_sz = (size_n == ln && dev_streq(text + size_s, size_n, text + ls, ln)) ? decl_size : 0u;
            if (size_n && eff_sz == 0u && decl_size != 0u) return false;
            label_sid = find_or_define_btf_sym(ls, ln, is_glb, eff_sz, true);
            if (label_sid < 0) return false;
            label_s = ls; label_n = ln;
            seen_label = true;
        }
        if (!saw_pop || !end_statement()) return false;

        if (seen_label || payload_len > 0) {
            if (!env.cdata_items || env.num_cdata_items >= env.max_cdata_items) return false;
            uint32_t off = UINT32_MAX;
            if (payload_len > 0) {
                off = tu_alloc_data(env, payload_len, 4);
                if (env.storage_exhausted) return false;
                for (unsigned i = 0; i < payload_len; ++i) env.data[off + i] = payload[i];
            }
            if (seen_label && label_sid >= 0) env.syms[label_sid].val = (off == UINT32_MAX) ? 0LL : (int64_t)off;
            env.cdata_items[env.num_cdata_items++] = CustomDataItem{
                seen_label ? (unsigned)label_sid : UINT32_MAX, off, payload_len, 4u, 0u, cidx, {0, 0}};
        }
        return true;
    }
    // File-scope executable `.pushsection <sec>, "ax"[, @progbits|%progbits]`
    // blocks defining pure AArch64 functions (e.g. apple_cpu_deep_wfi in
    // `.cpuidle.text`, dummy_tramp in `.text`).
    __device__ bool parse_exec_pushsection() {
        space();
        unsigned sec_s = 0, sec_n = 0;
        if (!section_name(sec_s, sec_n) || !is_safe_custom_sec(sec_s, sec_n, true)) return false;
        space();
        if (!take(",")) return false;
        space();
        if (!take("\"ax\"")) return false;
        space();
        if (take(",")) {
            space();
            if (!take("@progbits") && !take("%progbits")) return false;
        }
        if (!end_statement()) return false;

        // `.text` cannot carry CustomDataItems directly (SEC_TEXT == 1); emit
        // into `.text.asm` (SHF_ALLOC|SHF_EXECINSTR), which Linux links into .text.
        uint16_t section = 0;
        if (sec_n == 5 && dev_streq_cstr(text + sec_s, 5, ".text")) {
            const char* nm = ".text.asm";
            unsigned off = tu_alloc_synth(env, 10);
            if (off == UINT32_MAX) return false;
            for (unsigned i = 0; i < 10; ++i) env.synth_names[off + i] = nm[i];
            section = tu_get_or_add_custom_sec(env, src, off | 0x80000000u, 9, true, false, false, 4, false, false);
        } else {
            unsigned name = save(sec_s, sec_n);
            if (name == UINT32_MAX) return false;
            section = tu_get_or_add_custom_sec(env, src, name, sec_n, true, false, false, 4, false, false);
        }
        if (section < SEC_FIRST_CUSTOM) return false;
        uint16_t cidx = (uint16_t)(section - SEC_FIRST_CUSTOM);

        auto read_ident = [&](unsigned& start, unsigned& size) -> bool {
            space();
            if (p >= len || !is_ident_start_ch((unsigned char)text[p])) return false;
            start = p++;
            while (p < len && (is_ident_cont_ch((unsigned char)text[p]) || text[p] == '.')) ++p;
            size = p - start;
            return true;
        };
        auto parse_xreg = [](const char* s, unsigned n, bool allow_sp, unsigned& out_reg) -> bool {
            a64_trim_span(s, n);
            if (allow_sp && dev_streq_cstr(s, n, "sp")) { out_reg = 31u; return true; }
            if (dev_streq_cstr(s, n, "xzr")) { out_reg = 31u; return !allow_sp; }
            if (dev_streq_cstr(s, n, "lr")) { out_reg = 30u; return true; }
            if ((n != 2 && n != 3) || (s[0] != 'x' && s[0] != 'X') || s[1] < '0' || s[1] > '9') return false;
            unsigned r = (unsigned)(s[1] - '0');
            if (n == 3) {
                if (r == 0 || s[2] < '0' || s[2] > '9') return false;
                r = r * 10u + (unsigned)(s[2] - '0');
            }
            if (r > 30u) return false;
            out_reg = r;
            return true;
        };
        auto parse_wreg = [](const char* s, unsigned n, bool allow_sp, unsigned& out_reg) -> bool {
            a64_trim_span(s, n);
            if (allow_sp && dev_streq_cstr(s, n, "wsp")) { out_reg = 31u; return true; }
            if (dev_streq_cstr(s, n, "wzr")) { out_reg = 31u; return !allow_sp; }
            if ((n != 2 && n != 3) || (s[0] != 'w' && s[0] != 'W') || s[1] < '0' || s[1] > '9') return false;
            unsigned r = (unsigned)(s[1] - '0');
            if (n == 3) {
                if (r == 0 || s[2] < '0' || s[2] > '9') return false;
                r = r * 10u + (unsigned)(s[2] - '0');
            }
            if (r > 30u) return false;
            out_reg = r;
            return true;
        };

        uint32_t words[128];
        unsigned nwords = 0;
        struct NumLbl { uint16_t num; int pos; };
        NumLbl num_lbls[32];
        unsigned n_num_lbls = 0;
        // FwdFix kind: 0 = 19-bit (cbz/cbnz/b.cond), 1 = 14-bit (tbz/tbnz), 2 = 26-bit (b)
        struct FwdFix { unsigned word_idx; uint16_t num; uint8_t kind; };
        FwdFix fwd[32];
        unsigned nfwd = 0;
        struct ExecReloc { unsigned word_idx; unsigned target_sid; uint16_t rtype; };
        ExecReloc relocs[16];
        unsigned nrelocs = 0;
        struct VisDecl { unsigned s, n; bool is_global; };
        VisDecl vis[4];
        unsigned nvis = 0;

        auto find_num_lbl = [&](uint16_t num) -> int {
            for (unsigned i = 0; i < n_num_lbls; ++i)
                if (num_lbls[i].num == num) return num_lbls[i].pos;
            return -1;
        };
        auto parse_num_target = [](const char* s, unsigned n, uint16_t& out_num, bool& is_fwd) -> bool {
            if (n < 2 || n > 5) return false;
            char dir = s[n - 1];
            if (dir != 'b' && dir != 'f') return false;
            unsigned v = 0;
            for (unsigned i = 0; i + 1 < n; ++i) {
                if (s[i] < '0' || s[i] > '9') return false;
                v = v * 10u + (unsigned)(s[i] - '0');
            }
            if (v > 9999u) return false;
            out_num = (uint16_t)v;
            is_fwd = (dir == 'f');
            return true;
        };

        bool saw_type_func = false;
        bool saw_size_dir = false;
        uint32_t size_words = 0;
        bool seen_label = false;
        unsigned lbl_s = 0, lbl_n = 0;
        unsigned lbl_word = 0;
        bool seen_end_label = false;
        unsigned end_lbl_s = 0, end_lbl_n = 0;
        unsigned max_align = 4u;
        bool saw_pop = false;

        while (p < len) {
            if (take_kw(".popsection")) { saw_pop = true; break; }
            bool is_loc = take_kw(".local");
            if (is_loc || take_kw(".globl") || take_kw(".global")) {
                unsigned ns = 0, nn = 0;
                if (!space() || !read_ident(ns, nn) || !end_statement() || nvis >= 4) return false;
                vis[nvis++] = {ns, nn, !is_loc};
                continue;
            }
            if (take_kw(".type")) {
                unsigned ns = 0, nn = 0;
                if (!space() || !read_ident(ns, nn)) return false;
                space();
                if (!take(",")) return false;
                space();
                if (!take("@function") && !take("%function") && !take("STT_FUNC")) return false;
                if (!end_statement()) return false;
                saw_type_func = true;
                continue;
            }
            if (take_kw(".size")) {
                unsigned ns = 0, nn = 0;
                if (!space() || !read_ident(ns, nn)) return false;
                space();
                if (!take(",")) return false;
                space();
                if (!take(".")) return false;
                space();
                if (!take("-")) return false;
                unsigned bs = 0, bn = 0;
                if (!read_ident(bs, bn) || !end_statement()) return false;
                if (!seen_label || nn != lbl_n || bn != lbl_n ||
                    !dev_streq(text + ns, nn, text + lbl_s, lbl_n) ||
                    !dev_streq(text + bs, bn, text + lbl_s, lbl_n)) return false;
                saw_size_dir = true;
                size_words = nwords - lbl_word;
                continue;
            }
            if (take_kw(".balign")) {
                unsigned al = 0;
                if (seen_end_label || !space() || !byte_value(al) || al < 4 || (al & (al - 1)) || !end_statement()) return false;
                if (al > max_align) max_align = al;
                unsigned aw = al / 4u;
                while (nwords % aw) {
                    if (nwords >= 128) return false;
                    words[nwords++] = 0xd503201fu;
                }
                continue;
            }
            // Numeric local label `0:` .. `9999:`
            if (p + 1 < len && text[p] >= '0' && text[p] <= '9') {
                unsigned q = p;
                unsigned lnum = 0;
                unsigned ndig = 0;
                while (q < len && text[q] >= '0' && text[q] <= '9' && ndig < 4) {
                    lnum = lnum * 10u + (unsigned)(text[q] - '0');
                    ++q; ++ndig;
                }
                while (q < len && (text[q] == ' ' || text[q] == '\t')) ++q;
                if (q < len && text[q] == ':') {
                    if (seen_end_label) return false;
                    uint16_t d = (uint16_t)lnum;
                    p = q + 1;
                    end_statement();
                    bool updated = false;
                    for (unsigned li = 0; li < n_num_lbls; ++li) {
                        if (num_lbls[li].num == d) { num_lbls[li].pos = (int)nwords; updated = true; break; }
                    }
                    if (!updated) {
                        if (n_num_lbls >= 32) return false;
                        num_lbls[n_num_lbls++] = {d, (int)nwords};
                    }
                    // Resolve any pending forward branches to this label number
                    for (unsigned fi = 0; fi < nfwd; ++fi) {
                        if (fwd[fi].num == d) {
                            int delta = (int)nwords - (int)fwd[fi].word_idx;
                            if (fwd[fi].kind == 0) {
                                if (delta < -(1 << 18) || delta >= (1 << 18)) return false;
                                words[fwd[fi].word_idx] |= ((uint32_t)delta & 0x7ffffu) << 5;
                            } else if (fwd[fi].kind == 1) {
                                if (delta < -(1 << 13) || delta >= (1 << 13)) return false;
                                words[fwd[fi].word_idx] |= ((uint32_t)delta & 0x3fffu) << 5;
                            } else {
                                if (delta < -(1 << 25) || delta >= (1 << 25)) return false;
                                words[fwd[fi].word_idx] |= ((uint32_t)delta & 0x3ffffffu);
                            }
                            fwd[fi].num = 0xffffu;
                        }
                    }
                    continue;
                }
            }
            // Function or trailing end label `<ident>:`
            if (has_label_ahead()) {
                if (!seen_label) {
                    if (nwords != 0) return false;
                    if (!read_ident(lbl_s, lbl_n)) return false;
                    space();
                    if (!take(":")) return false;
                    end_statement();
                    seen_label = true;
                    lbl_word = nwords;
                    continue;
                }
                if (seen_end_label || nwords == 0) return false;
                if (!read_ident(end_lbl_s, end_lbl_n)) return false;
                space();
                if (!take(":")) return false;
                end_statement();
                seen_end_label = true;
                continue;
            }

            // Instruction line
            if (!seen_label || seen_end_label || nwords >= 128) return false;
            unsigned ls = p;
            while (p < len && text[p] != '\n' && text[p] != ';') ++p;
            const char* line = text + ls;
            unsigned llen = p - ls;
            if (!end_statement()) return false;
            // Strip `//` comment
            for (unsigned ci = 0; ci + 1 < llen; ++ci) {
                if (line[ci] == '/' && line[ci + 1] == '/') { llen = ci; break; }
            }
            a64_trim_span(line, llen);
            if (!llen) continue;

            // Normalize tabs and repeated spaces to single spaces
            char norm[128];
            unsigned nlen = 0;
            for (unsigned k = 0; k < llen; ++k) {
                char c = (line[k] == '\t') ? ' ' : line[k];
                if (c == ' ' && nlen > 0 && norm[nlen - 1] == ' ') continue;
                if (nlen + 1 >= sizeof(norm)) return false;
                norm[nlen++] = c;
            }
            norm[nlen] = 0;

            uint32_t bw = a64_barrier(norm, nlen, true);
            if (bw) { words[nwords++] = bw; continue; }

            // Parse mnemonic + operand substring
            unsigned mp = 0;
            while (mp < nlen && norm[mp] != ' ') ++mp;
            const char* mn = norm;
            unsigned mln = mp;
            const char* ops = norm + mp;
            unsigned oln = nlen - mp;
            a64_trim_span(ops, oln);
            auto mn_eq = [&](const char* lit) { return dev_streq_cstr(mn, mln, lit); };

            if (mn_eq(".inst")) {
                uint32_t w = 0;
                if (!a64_eval_u32_expr(ops, oln, w)) return false;
                words[nwords++] = w;
                continue;
            }
            if (mn_eq("ret")) {
                unsigned rn = 30u;
                if (oln > 0 && !parse_xreg(ops, oln, false, rn)) return false;
                words[nwords++] = 0xd65f0000u | (rn << 5);
                continue;
            }
            if (mn_eq("movz") || mn_eq("movk") || mn_eq("mov")) {
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                const char* op1 = ops + c1 + 1;
                unsigned n1 = oln - c1 - 1;
                a64_trim_span(op1, n1);
                if (mn_eq("mov") && (n1 == 0 || op1[0] != '#')) {
                    unsigned rd = 0, rm = 0;
                    if (!parse_xreg(ops, c1, true, rd) || !parse_xreg(op1, n1, true, rm))
                        return false;
                    if (rd == 31u && rm == 31u) return false;
                    if (rd == 31u || rm == 31u) words[nwords++] = 0x91000000u | (rm << 5) | rd;
                    else words[nwords++] = 0xaa0003e0u | (rm << 16) | rd;
                    continue;
                }
                unsigned rd = 0;
                bool is64 = parse_xreg(ops, c1, false, rd);
                if (!is64 && !parse_wreg(ops, c1, false, rd)) return false;
                if (rd == 31u) return false; // xzr/wzr invalid as movz/movk dst
                unsigned c2 = 0;
                while (c2 < n1 && op1[c2] != ',') ++c2;
                const char* ims = op1;
                unsigned imn = c2;
                a64_trim_span(ims, imn);
                if (imn < 2 || ims[0] != '#') return false;
                uint64_t imm = 0;
                if (!a64_eval_u64_expr(ims + 1, imn - 1, imm) || imm > 0xffffULL) return false;
                unsigned hw = 0;
                if (c2 < n1) {
                    if (mn_eq("mov")) return false;
                    const char* shs = op1 + c2 + 1;
                    unsigned shn = n1 - c2 - 1;
                    a64_trim_span(shs, shn);
                    if (shn < 5 || !dev_streq_cstr(shs, 4, "lsl ")) return false;
                    shs += 4; shn -= 4;
                    a64_trim_span(shs, shn);
                    if (shn < 2 || shs[0] != '#') return false;
                    uint64_t sh = 0;
                    if (!a64_eval_u64_expr(shs + 1, shn - 1, sh)) return false;
                    if ((sh & 15ULL) != 0ULL || sh > (is64 ? 48ULL : 16ULL)) return false;
                    hw = (unsigned)(sh >> 4);
                }
                uint32_t base = mn_eq("movk")
                    ? (is64 ? 0xf2800000u : 0x72800000u)
                    : (is64 ? 0xd2800000u : 0x52800000u);
                words[nwords++] = base | (hw << 21) | ((uint32_t)imm << 5) | rd;
                continue;
            }
            if (mn_eq("cmp")) {
                // `cmp xN/wN, #imm12[, lsl #12]`
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned rn = 0;
                bool is64 = parse_xreg(ops, c1, true, rn);
                if (!is64 && !parse_wreg(ops, c1, true, rn)) return false;
                const char* op1 = ops + c1 + 1;
                unsigned n1 = oln - c1 - 1;
                a64_trim_span(op1, n1);
                unsigned c2 = 0;
                while (c2 < n1 && op1[c2] != ',') ++c2;
                const char* ims = op1;
                unsigned imn = c2;
                a64_trim_span(ims, imn);
                if (imn < 2 || ims[0] != '#') return false;
                uint64_t imm = 0;
                if (!a64_eval_u64_expr(ims + 1, imn - 1, imm) || imm > 0xfffULL) return false;
                unsigned sh = 0;
                if (c2 < n1) {
                    const char* shs = op1 + c2 + 1;
                    unsigned shn = n1 - c2 - 1;
                    a64_trim_span(shs, shn);
                    if (shn < 5 || !dev_streq_cstr(shs, 4, "lsl ")) return false;
                    shs += 4; shn -= 4;
                    a64_trim_span(shs, shn);
                    if (shn < 2 || shs[0] != '#') return false;
                    uint64_t sv = 0;
                    if (!a64_eval_u64_expr(shs + 1, shn - 1, sv) || (sv != 0ULL && sv != 12ULL)) return false;
                    sh = (sv == 12ULL) ? 1u : 0u;
                }
                words[nwords++] = (is64 ? 0xf100001fu : 0x7100001fu) | (sh << 22) | ((uint32_t)imm << 10) | (rn << 5);
                continue;
            }
            if (mn_eq("mrs") || mn_eq("msr")) {
                bool is_write = mn_eq("msr");
                unsigned comma = 0;
                while (comma < oln && ops[comma] != ',') ++comma;
                if (comma >= oln) return false;
                const char* a0 = ops; unsigned n0 = comma;
                const char* a1 = ops + comma + 1; unsigned n1 = oln - comma - 1;
                a64_trim_span(a0, n0); a64_trim_span(a1, n1);
                const char* sreg = is_write ? a0 : a1;
                unsigned slen = is_write ? n0 : n1;
                const char* rstr = is_write ? a1 : a0;
                unsigned rlen = is_write ? n1 : n0;
                char low_sreg[32];
                if (!slen || slen > sizeof(low_sreg)) return false;
                for (unsigned k = 0; k < slen; ++k) {
                    char c = sreg[k];
                    low_sreg[k] = (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
                }
                if (is_write && (dev_streq_cstr(low_sreg, slen, "daifset") ||
                                 dev_streq_cstr(low_sreg, slen, "daifclr"))) {
                    if (rlen < 2 || rstr[0] != '#') return false;
                    uint64_t imm = 0;
                    if (!a64_eval_u64_expr(rstr + 1, rlen - 1, imm) || imm > 15ULL) return false;
                    uint32_t base = dev_streq_cstr(low_sreg, slen, "daifset") ? 0xd50340dfu : 0xd50340ffu;
                    words[nwords++] = base | ((uint32_t)imm << 8);
                    continue;
                }
                unsigned rt = 0;
                if (!parse_xreg(rstr, rlen, false, rt)) return false;
                unsigned field = A64SysReg{low_sreg, slen, 0}.reg_field(is_write);
                if (!field) return false;
                words[nwords++] = (is_write ? 0xd5000000u : 0xd5200000u) | (field << 5) | rt;
                continue;
            }
            if (mn_eq("orr") || mn_eq("and") || mn_eq("bic")) {
                // Immediate: `orr/and/bic xD, xN, #<expr>` (Rd=31 is sp, Rn=31 is xzr)
                // Shifted register (`orr` only): `orr xD/wD, xN/wN, xM/wM[, lsl #<sh>]`
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned c2 = c1 + 1;
                while (c2 < oln && ops[c2] != ',') ++c2;
                if (c2 >= oln) return false;
                const char* ims = ops + c2 + 1;
                unsigned imn = oln - c2 - 1;
                a64_trim_span(ims, imn);
                if (mn_eq("orr") && (imn == 0 || ims[0] != '#')) {
                    unsigned c3 = 0;
                    while (c3 < imn && ims[c3] != ',') ++c3;
                    unsigned rd = 0, rn = 0, rm = 0;
                    bool is64 = parse_xreg(ops, c1, false, rd);
                    if (is64) {
                        if (!parse_xreg(ops + c1 + 1, c2 - c1 - 1, false, rn) ||
                            !parse_xreg(ims, c3, false, rm)) return false;
                    } else {
                        if (!parse_wreg(ops, c1, false, rd) ||
                            !parse_wreg(ops + c1 + 1, c2 - c1 - 1, false, rn) ||
                            !parse_wreg(ims, c3, false, rm)) return false;
                    }
                    uint64_t sh = 0;
                    if (c3 < imn) {
                        const char* shs = ims + c3 + 1;
                        unsigned shn = imn - c3 - 1;
                        a64_trim_span(shs, shn);
                        if (shn < 5 || !dev_streq_cstr(shs, 4, "lsl ")) return false;
                        shs += 4; shn -= 4;
                        a64_trim_span(shs, shn);
                        if (shn < 2 || shs[0] != '#' ||
                            !a64_eval_u64_expr(shs + 1, shn - 1, sh) ||
                            sh >= (is64 ? 64ULL : 32ULL)) return false;
                    }
                    words[nwords++] = (is64 ? 0xaa000000u : 0x2a000000u) | (rm << 16) |
                                      ((uint32_t)sh << 10) | (rn << 5) | rd;
                    continue;
                }
                unsigned rd = 0, rn = 0;
                if (!parse_xreg(ops, c1, true, rd) || !parse_xreg(ops + c1 + 1, c2 - c1 - 1, false, rn))
                    return false;
                if (imn < 2 || ims[0] != '#') return false;
                uint64_t val = 0;
                if (!a64_eval_u64_expr(ims + 1, imn - 1, val)) return false;
                if (mn_eq("bic")) val = ~val;
                uint32_t enc = 0;
                if (!a64_encode_bitmask64(val, enc)) return false;
                uint32_t base = mn_eq("orr") ? 0xb2000000u : 0x92000000u;
                words[nwords++] = base | (enc << 10) | (rn << 5) | rd;
                continue;
            }
            if (mn_eq("ubfx")) {
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned c2 = c1 + 1;
                while (c2 < oln && ops[c2] != ',') ++c2;
                if (c2 >= oln) return false;
                unsigned c3 = c2 + 1;
                while (c3 < oln && ops[c3] != ',') ++c3;
                if (c3 >= oln) return false;
                unsigned rd = 0, rn = 0;
                bool is64 = parse_xreg(ops, c1, false, rd);
                if (is64) {
                    if (!parse_xreg(ops + c1 + 1, c2 - c1 - 1, false, rn)) return false;
                } else {
                    if (!parse_wreg(ops, c1, false, rd) ||
                        !parse_wreg(ops + c1 + 1, c2 - c1 - 1, false, rn)) return false;
                }
                const char* lsbs = ops + c2 + 1; unsigned lsbn = c3 - c2 - 1;
                const char* ws = ops + c3 + 1; unsigned wn = oln - c3 - 1;
                a64_trim_span(lsbs, lsbn); a64_trim_span(ws, wn);
                if (lsbn < 2 || lsbs[0] != '#' || wn < 2 || ws[0] != '#') return false;
                uint64_t lsb = 0, width = 0;
                if (!a64_eval_u64_expr(lsbs + 1, lsbn - 1, lsb) ||
                    !a64_eval_u64_expr(ws + 1, wn - 1, width)) return false;
                uint64_t maxb = is64 ? 64ULL : 32ULL;
                if (width < 1ULL || lsb >= maxb || width > maxb - lsb) return false;
                words[nwords++] = (is64 ? 0xd3400000u : 0x53000000u) |
                                  ((uint32_t)lsb << 16) | ((uint32_t)(lsb + width - 1ULL) << 10) |
                                  (rn << 5) | rd;
                continue;
            }
            if (mn_eq("add") || mn_eq("subs")) {
                bool is_subs = mn_eq("subs");
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned c2 = c1 + 1;
                while (c2 < oln && ops[c2] != ',') ++c2;
                if (c2 >= oln) return false;
                const char* op2 = ops + c2 + 1;
                unsigned n2 = oln - c2 - 1;
                a64_trim_span(op2, n2);
                if (!is_subs && n2 > 6 && dev_streq_cstr(op2, 6, ":lo12:")) {
                    unsigned rd = 0, rn = 0;
                    if (!parse_xreg(ops, c1, true, rd) ||
                        !parse_xreg(ops + c1 + 1, c2 - c1 - 1, true, rn)) return false;
                    const char* sn = op2 + 6;
                    unsigned snl = n2 - 6;
                    a64_trim_span(sn, snl);
                    if (nrelocs >= 16) return false;
                    int target = lookup_or_extern_sym(sn, snl);
                    if (target < 0) return false;
                    relocs[nrelocs++] = {nwords, (unsigned)target, 277u}; // R_AARCH64_ADD_ABS_LO12_NC
                    words[nwords++] = 0x91000000u | (rn << 5) | rd;
                    continue;
                }
                if (n2 >= 2 && op2[0] == '#') {
                    unsigned rd = 0, rn = 0;
                    bool is64 = parse_xreg(ops, c1, !is_subs, rd);
                    if (is64) {
                        if (!parse_xreg(ops + c1 + 1, c2 - c1 - 1, true, rn)) return false;
                    } else {
                        if (!parse_wreg(ops, c1, !is_subs, rd) ||
                            !parse_wreg(ops + c1 + 1, c2 - c1 - 1, true, rn)) return false;
                    }
                    unsigned c3 = 0;
                    while (c3 < n2 && op2[c3] != ',') ++c3;
                    const char* ims = op2;
                    unsigned imn = c3;
                    a64_trim_span(ims, imn);
                    uint64_t imm = 0;
                    if (imn < 2 || ims[0] != '#' ||
                        !a64_eval_u64_expr(ims + 1, imn - 1, imm) || imm > 0xfffULL) return false;
                    unsigned sh = 0;
                    if (c3 < n2) {
                        const char* shs = op2 + c3 + 1;
                        unsigned shn = n2 - c3 - 1;
                        a64_trim_span(shs, shn);
                        if (shn < 5 || !dev_streq_cstr(shs, 4, "lsl ")) return false;
                        shs += 4; shn -= 4;
                        a64_trim_span(shs, shn);
                        uint64_t sv = 0;
                        if (shn < 2 || shs[0] != '#' ||
                            !a64_eval_u64_expr(shs + 1, shn - 1, sv) || (sv != 0ULL && sv != 12ULL)) return false;
                        sh = (sv == 12ULL) ? 1u : 0u;
                    }
                    uint32_t base = is_subs
                        ? (is64 ? 0xf1000000u : 0x71000000u)
                        : (is64 ? 0x91000000u : 0x11000000u);
                    words[nwords++] = base | (sh << 22) | ((uint32_t)imm << 10) | (rn << 5) | rd;
                    continue;
                }
                if (is_subs) return false;
                unsigned c3 = 0;
                while (c3 < n2 && op2[c3] != ',') ++c3;
                unsigned rd = 0, rn = 0, rm = 0;
                bool is64 = parse_xreg(ops, c1, false, rd);
                if (is64) {
                    if (!parse_xreg(ops + c1 + 1, c2 - c1 - 1, false, rn) ||
                        !parse_xreg(op2, c3, false, rm)) return false;
                } else {
                    if (!parse_wreg(ops, c1, false, rd) ||
                        !parse_wreg(ops + c1 + 1, c2 - c1 - 1, false, rn) ||
                        !parse_wreg(op2, c3, false, rm)) return false;
                }
                uint64_t sh = 0;
                if (c3 < n2) {
                    const char* shs = op2 + c3 + 1;
                    unsigned shn = n2 - c3 - 1;
                    a64_trim_span(shs, shn);
                    if (shn < 5 || !dev_streq_cstr(shs, 4, "lsl ")) return false;
                    shs += 4; shn -= 4;
                    a64_trim_span(shs, shn);
                    if (shn < 2 || shs[0] != '#' ||
                        !a64_eval_u64_expr(shs + 1, shn - 1, sh) ||
                        sh >= (is64 ? 64ULL : 32ULL)) return false;
                }
                words[nwords++] = (is64 ? 0x8b000000u : 0x0b000000u) | (rm << 16) |
                                  ((uint32_t)sh << 10) | (rn << 5) | rd;
                continue;
            }
            if (mn_eq("lsl") || mn_eq("lsr")) {
                bool is_lsr = mn_eq("lsr");
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned c2 = c1 + 1;
                while (c2 < oln && ops[c2] != ',') ++c2;
                if (c2 >= oln) return false;
                unsigned rd = 0, rn = 0;
                bool is64 = parse_xreg(ops, c1, false, rd);
                if (is64) {
                    if (!parse_xreg(ops + c1 + 1, c2 - c1 - 1, false, rn)) return false;
                } else {
                    if (!parse_wreg(ops, c1, false, rd) ||
                        !parse_wreg(ops + c1 + 1, c2 - c1 - 1, false, rn)) return false;
                }
                const char* op2 = ops + c2 + 1;
                unsigned n2 = oln - c2 - 1;
                a64_trim_span(op2, n2);
                if (n2 >= 2 && op2[0] == '#') {
                    uint64_t sh = 0;
                    unsigned w = is64 ? 64u : 32u;
                    if (!a64_eval_u64_expr(op2 + 1, n2 - 1, sh) || sh >= w) return false;
                    unsigned immr = is_lsr ? (unsigned)sh : (sh ? (w - (unsigned)sh) : 0u);
                    unsigned imms = is_lsr ? (w - 1u) : (w - 1u - (unsigned)sh);
                    words[nwords++] = (is64 ? 0xd3400000u : 0x53000000u) |
                                      (immr << 16) | (imms << 10) | (rn << 5) | rd;
                    continue;
                }
                unsigned rm = 0;
                if (!(is64 ? parse_xreg(op2, n2, false, rm) : parse_wreg(op2, n2, false, rm))) return false;
                uint32_t base = is_lsr
                    ? (is64 ? 0x9ac02400u : 0x1ac02400u)
                    : (is64 ? 0x9ac02000u : 0x1ac02000u);
                words[nwords++] = base | (rm << 16) | (rn << 5) | rd;
                continue;
            }
            if (mn_eq("clz")) {
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned rd = 0, rn = 0;
                bool is64 = parse_xreg(ops, c1, false, rd);
                if (is64) {
                    if (!parse_xreg(ops + c1 + 1, oln - c1 - 1, false, rn)) return false;
                } else {
                    if (!parse_wreg(ops, c1, false, rd) ||
                        !parse_wreg(ops + c1 + 1, oln - c1 - 1, false, rn)) return false;
                }
                words[nwords++] = (is64 ? 0xdac01000u : 0x5ac01000u) | (rn << 5) | rd;
                continue;
            }
            if (mn_eq("dc")) {
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                const char* dop = ops; unsigned dn = c1;
                a64_trim_span(dop, dn);
                char low_op[16];
                if (!dn || dn > sizeof(low_op)) return false;
                for (unsigned k = 0; k < dn; ++k) {
                    char c = dop[k];
                    low_op[k] = (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
                }
                uint32_t base = A64DcInsn::op_base(low_op, dn);
                unsigned rt = 0;
                if (!base || !parse_xreg(ops + c1 + 1, oln - c1 - 1, false, rt)) return false;
                words[nwords++] = base | rt;
                continue;
            }
            if (mn_eq("adrp")) {
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned rd = 0;
                if (!parse_xreg(ops, c1, false, rd) || rd == 31u || nrelocs >= 16) return false;
                const char* sn = ops + c1 + 1;
                unsigned snl = oln - c1 - 1;
                a64_trim_span(sn, snl);
                int target = lookup_or_extern_sym(sn, snl);
                if (target < 0) return false;
                relocs[nrelocs++] = {nwords, (unsigned)target, 275u}; // R_AARCH64_ADR_PREL_PG_HI21
                words[nwords++] = 0x90000000u | rd;
                continue;
            }
            if (mn_eq("b")) {
                uint16_t d = 0; bool is_fwd = false;
                if (parse_num_target(ops, oln, d, is_fwd)) {
                    if (!is_fwd) {
                        int pos = find_num_lbl(d);
                        if (pos < 0) return false;
                        int delta = pos - (int)nwords;
                        if (delta < -(1 << 25) || delta >= (1 << 25)) return false;
                        words[nwords++] = 0x14000000u | ((uint32_t)delta & 0x3ffffffu);
                    } else {
                        if (nfwd >= 32) return false;
                        fwd[nfwd++] = {nwords, d, 2};
                        words[nwords++] = 0x14000000u;
                    }
                    continue;
                }
                if (nrelocs >= 16) return false;
                int target = lookup_or_extern_sym(ops, oln);
                if (target < 0) return false;
                relocs[nrelocs++] = {nwords, (unsigned)target, 282u}; // R_AARCH64_JUMP26
                words[nwords++] = 0x14000000u;
                continue;
            }
            if (mln == 4 && mn[0] == 'b' && mn[1] == '.') {
                const char* cc = mn + 2;
                unsigned cond = 16u;
                if (dev_streq_cstr(cc, 2, "eq")) cond = 0u;
                else if (dev_streq_cstr(cc, 2, "ne")) cond = 1u;
                else if (dev_streq_cstr(cc, 2, "cs") || dev_streq_cstr(cc, 2, "hs")) cond = 2u;
                else if (dev_streq_cstr(cc, 2, "cc") || dev_streq_cstr(cc, 2, "lo")) cond = 3u;
                else if (dev_streq_cstr(cc, 2, "mi")) cond = 4u;
                else if (dev_streq_cstr(cc, 2, "pl")) cond = 5u;
                else if (dev_streq_cstr(cc, 2, "vs")) cond = 6u;
                else if (dev_streq_cstr(cc, 2, "vc")) cond = 7u;
                else if (dev_streq_cstr(cc, 2, "hi")) cond = 8u;
                else if (dev_streq_cstr(cc, 2, "ls")) cond = 9u;
                else if (dev_streq_cstr(cc, 2, "ge")) cond = 10u;
                else if (dev_streq_cstr(cc, 2, "lt")) cond = 11u;
                else if (dev_streq_cstr(cc, 2, "gt")) cond = 12u;
                else if (dev_streq_cstr(cc, 2, "le")) cond = 13u;
                else if (dev_streq_cstr(cc, 2, "al")) cond = 14u;
                uint16_t d = 0; bool is_fwd = false;
                if (cond > 14u || !parse_num_target(ops, oln, d, is_fwd)) return false;
                uint32_t base = 0x54000000u | cond;
                if (!is_fwd) {
                    int pos = find_num_lbl(d);
                    if (pos < 0) return false;
                    int delta = pos - (int)nwords;
                    if (delta < -(1 << 18) || delta >= (1 << 18)) return false;
                    words[nwords++] = base | (((uint32_t)delta & 0x7ffffu) << 5);
                } else {
                    if (nfwd >= 32) return false;
                    fwd[nfwd++] = {nwords, d, 0};
                    words[nwords++] = base;
                }
                continue;
            }
            if (mn_eq("tbz") || mn_eq("tbnz")) {
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned c2 = c1 + 1;
                while (c2 < oln && ops[c2] != ',') ++c2;
                if (c2 >= oln) return false;
                unsigned rt = 0;
                bool is64 = parse_xreg(ops, c1, false, rt);
                if (!is64 && !parse_wreg(ops, c1, false, rt)) return false;
                const char* bs = ops + c1 + 1;
                unsigned bn = c2 - c1 - 1;
                a64_trim_span(bs, bn);
                if (bn < 2 || bs[0] != '#') return false;
                uint64_t bit = 0;
                if (!a64_eval_u64_expr(bs + 1, bn - 1, bit) || bit > (is64 ? 63ULL : 31ULL)) return false;
                const char* tgt = ops + c2 + 1;
                unsigned tn = oln - c2 - 1;
                a64_trim_span(tgt, tn);
                uint16_t d = 0; bool is_fwd = false;
                if (!parse_num_target(tgt, tn, d, is_fwd)) return false;
                uint32_t base = (mn_eq("tbz") ? 0x36000000u : 0x37000000u) |
                                (((uint32_t)bit >> 5) << 31) | (((uint32_t)bit & 31u) << 19) | rt;
                if (!is_fwd) {
                    int pos = find_num_lbl(d);
                    if (pos < 0) return false;
                    int delta = pos - (int)nwords;
                    if (delta < -(1 << 13) || delta >= (1 << 13)) return false;
                    words[nwords++] = base | (((uint32_t)delta & 0x3fffu) << 5);
                } else {
                    if (nfwd >= 32) return false;
                    fwd[nfwd++] = {nwords, d, 1};
                    words[nwords++] = base;
                }
                continue;
            }
            if (mn_eq("cbz") || mn_eq("cbnz")) {
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned rt = 0;
                if (!parse_xreg(ops, c1, false, rt)) return false;
                const char* tgt = ops + c1 + 1;
                unsigned tn = oln - c1 - 1;
                a64_trim_span(tgt, tn);
                uint16_t d = 0; bool is_fwd = false;
                if (!parse_num_target(tgt, tn, d, is_fwd)) return false;
                uint32_t base = (mn_eq("cbz") ? 0xb4000000u : 0xb5000000u) | rt;
                if (!is_fwd) {
                    int pos = find_num_lbl(d);
                    if (pos < 0) return false;
                    int delta = pos - (int)nwords;
                    if (delta < -(1 << 18) || delta >= (1 << 18)) return false;
                    words[nwords++] = base | (((uint32_t)delta & 0x7ffffu) << 5);
                } else {
                    if (nfwd >= 32) return false;
                    fwd[nfwd++] = {nwords, d, 0};
                    words[nwords++] = base;
                }
                continue;
            }
            if (mn_eq("str") || mn_eq("ldr")) {
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned rt = 0;
                bool is64 = parse_xreg(ops, c1, false, rt);
                if (!is64 && !parse_wreg(ops, c1, false, rt)) return false;
                const char* mem = ops + c1 + 1;
                unsigned mn_len = oln - c1 - 1;
                a64_trim_span(mem, mn_len);
                if (is64 && mn_eq("str") && mn_len > 6 && dev_streq_cstr(mem, 4, "[sp,") && mem[mn_len - 1] == '!' && mem[mn_len - 2] == ']') {
                    const char* ims = mem + 4;
                    unsigned imn = mn_len - 6;
                    a64_trim_span(ims, imn);
                    if (imn < 2 || ims[0] != '#') return false;
                    uint64_t uv = 0;
                    if (!a64_eval_u64_expr(ims + 1, imn - 1, uv)) return false;
                    int64_t sv = (int64_t)uv;
                    if (sv < -256 || sv > 255) return false;
                    words[nwords++] = 0xf8000c00u | (((uint32_t)sv & 0x1ffu) << 12) | (31u << 5) | rt;
                    continue;
                }
                if (is64 && mn_eq("ldr") && mn_len > 6 && dev_streq_cstr(mem, 5, "[sp],")) {
                    const char* ims = mem + 5;
                    unsigned imn = mn_len - 5;
                    a64_trim_span(ims, imn);
                    if (imn < 2 || ims[0] != '#') return false;
                    uint64_t uv = 0;
                    if (!a64_eval_u64_expr(ims + 1, imn - 1, uv)) return false;
                    int64_t sv = (int64_t)uv;
                    if (sv < -256 || sv > 255) return false;
                    words[nwords++] = 0xf8400400u | (((uint32_t)sv & 0x1ffu) << 12) | (31u << 5) | rt;
                    continue;
                }
                // Unsigned scaled offset: `[xN]` or `[xN, #imm]`
                if (mn_len >= 4 && mem[0] == '[' && mem[mn_len - 1] == ']') {
                    const char* inner = mem + 1;
                    unsigned ilen = mn_len - 2;
                    a64_trim_span(inner, ilen);
                    unsigned mc = 0;
                    while (mc < ilen && inner[mc] != ',') ++mc;
                    unsigned rn = 0;
                    if (!parse_xreg(inner, mc, true, rn)) return false;
                    uint64_t off_v = 0;
                    if (mc < ilen) {
                        const char* ims = inner + mc + 1;
                        unsigned imn = ilen - mc - 1;
                        a64_trim_span(ims, imn);
                        if (imn < 2 || ims[0] != '#') return false;
                        if (!a64_eval_u64_expr(ims + 1, imn - 1, off_v)) return false;
                    }
                    unsigned shift = is64 ? 3u : 2u;
                    uint64_t mask = (1ULL << shift) - 1ULL;
                    if ((off_v & mask) != 0ULL || (off_v >> shift) >= 4096ULL) return false;
                    uint32_t base = mn_eq("str")
                        ? (is64 ? 0xf9000000u : 0xb9000000u)
                        : (is64 ? 0xf9400000u : 0xb9400000u);
                    words[nwords++] = base | (((uint32_t)(off_v >> shift)) << 10) | (rn << 5) | rt;
                    continue;
                }
                return false;
            }
            if (mn_eq("stp") || mn_eq("ldp")) {
                // `stp xT1, xT2, [sp, #<imm>]!` or `ldp xT1, xT2, [sp], #<imm>`
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned c2 = c1 + 1;
                while (c2 < oln && ops[c2] != ',') ++c2;
                if (c2 >= oln) return false;
                unsigned rt1 = 0, rt2 = 0;
                if (!parse_xreg(ops, c1, false, rt1) || !parse_xreg(ops + c1 + 1, c2 - c1 - 1, false, rt2))
                    return false;
                const char* mem = ops + c2 + 1;
                unsigned mn_len = oln - c2 - 1;
                a64_trim_span(mem, mn_len);
                if (mn_eq("stp") && mn_len > 6 && dev_streq_cstr(mem, 4, "[sp,") && mem[mn_len - 1] == '!' && mem[mn_len - 2] == ']') {
                    const char* ims = mem + 4;
                    unsigned imn = mn_len - 6;
                    a64_trim_span(ims, imn);
                    if (imn < 2 || ims[0] != '#') return false;
                    uint64_t uv = 0;
                    if (!a64_eval_u64_expr(ims + 1, imn - 1, uv)) return false;
                    int64_t sv = (int64_t)uv;
                    if ((sv & 7) != 0 || sv < -512 || sv > 504) return false;
                    words[nwords++] = 0xa9800000u | ((((uint32_t)(sv / 8)) & 0x7fu) << 15) | (rt2 << 10) | (31u << 5) | rt1;
                    continue;
                }
                if (mn_eq("ldp") && mn_len > 6 && dev_streq_cstr(mem, 5, "[sp],")) {
                    const char* ims = mem + 5;
                    unsigned imn = mn_len - 5;
                    a64_trim_span(ims, imn);
                    if (imn < 2 || ims[0] != '#') return false;
                    uint64_t uv = 0;
                    if (!a64_eval_u64_expr(ims + 1, imn - 1, uv)) return false;
                    int64_t sv = (int64_t)uv;
                    if ((sv & 7) != 0 || sv < -512 || sv > 504) return false;
                    words[nwords++] = 0xa8c00000u | ((((uint32_t)(sv / 8)) & 0x7fu) << 15) | (rt2 << 10) | (31u << 5) | rt1;
                    continue;
                }
                return false;
            }
            return false;
        }
        if (!saw_pop || !end_statement() || !seen_label || nwords == 0) return false;
        for (unsigned fi = 0; fi < nfwd; ++fi)
            if (fwd[fi].num != 0xffffu) return false;
        unsigned need_items = seen_end_label ? 2u : 1u;
        if (!env.cdata_items || env.num_cdata_items + need_items > env.max_cdata_items) return false;
        if (env.num_data_relocs + nrelocs > env.max_data_relocs) return false;

        auto lookup_vis = [&](unsigned s, unsigned n) -> bool {
            bool glb = false;
            for (unsigned vi = 0; vi < nvis; ++vi) {
                if (vis[vi].n == n && dev_streq(text + vis[vi].s, vis[vi].n, text + s, n))
                    glb = vis[vi].is_global;
            }
            return glb;
        };

        uint64_t h = fnv1a_hash(text + lbl_s, lbl_n);
        int sid = tu_find_sym(env, src, env.sym_hash, h, text + lbl_s, lbl_n);
        bool is_glb = lookup_vis(lbl_s, lbl_n);
        uint32_t code_bytes = saw_size_dir ? (size_words * 4u)
                            : saw_type_func ? ((nwords - lbl_word) * 4u) : 0u;
        bool deferred_proto = false;
        if (sid >= 0) {
            SymRec& s = env.syms[sid];
            if ((s.kind != SYM_FUNC && s.kind != SYM_VAR) || s.is_defined || s.asm_name_len) return false;
            // Preserve a deferred prototype (`type_id == UINT32_MAX`, `val == didx`)
            // so `run_deferred_func_decl_dev` still parses its real C signature.
            if (s.kind == SYM_FUNC && s.type_id == UINT32_MAX) deferred_proto = true;
            if (saw_type_func && s.kind == SYM_VAR && s.type_id == TID_VOID) s.kind = SYM_FUNC;
            s.linkage = is_glb ? LINK_GLOBAL : LINK_STATIC;
            s.section = section;
            s.is_defined = 1;
            s.retain_object = 1;
            if (code_bytes) s.elf_size = code_bytes;
        } else {
            // Mark `type_id = TID_VOID` so a subsequent C prototype upgrades it to
            // its exact signature (handling non-void/parameterized prototypes cleanly).
            SymRec s{};
            s.name_hash = h;
            s.name_off = save(lbl_s, lbl_n);
            if (s.name_off == UINT32_MAX) return false;
            s.name_len = lbl_n;
            s.kind = saw_type_func ? SYM_FUNC : SYM_VAR;
            s.type_id = TID_VOID;
            s.linkage = is_glb ? LINK_GLOBAL : LINK_STATIC;
            s.section = section;
            s.is_defined = 1;
            s.retain_object = 1;
            s.elf_size = code_bytes;
            sid = tu_add_sym(env, env.sym_hash, s);
            if (sid < 0) return false;
        }

        int end_sid = -1;
        if (seen_end_label) {
            uint64_t eh = fnv1a_hash(text + end_lbl_s, end_lbl_n);
            end_sid = tu_find_sym(env, src, env.sym_hash, eh, text + end_lbl_s, end_lbl_n);
            bool end_glb = lookup_vis(end_lbl_s, end_lbl_n);
            if (end_sid >= 0) {
                SymRec& es = env.syms[end_sid];
                if ((es.kind != SYM_VAR && es.kind != SYM_FUNC) || es.is_defined || es.asm_name_len) return false;
                es.linkage = end_glb ? LINK_GLOBAL : LINK_STATIC;
                es.section = section;
                es.is_defined = 1;
                es.retain_object = 1;
                es.elf_size = 0;
            } else {
                SymRec es{};
                es.name_hash = eh;
                es.name_off = save(end_lbl_s, end_lbl_n);
                if (es.name_off == UINT32_MAX) return false;
                es.name_len = end_lbl_n;
                es.kind = SYM_VAR;
                es.type_id = TID_VOID;
                es.linkage = end_glb ? LINK_GLOBAL : LINK_STATIC;
                es.section = section;
                es.is_defined = 1;
                es.retain_object = 1;
                es.elf_size = 0;
                end_sid = tu_add_sym(env, env.sym_hash, es);
                if (end_sid < 0) return false;
            }
        }

        unsigned total_bytes = nwords * 4u;
        unsigned off = tu_alloc_data(env, total_bytes, max_align);
        if (env.storage_exhausted) return false;
        for (unsigned i = 0; i < nwords; ++i) {
            uint32_t w = words[i];
            env.data[off + 4u * i + 0u] = (uint8_t)(w & 0xFFu);
            env.data[off + 4u * i + 1u] = (uint8_t)((w >> 8) & 0xFFu);
            env.data[off + 4u * i + 2u] = (uint8_t)((w >> 16) & 0xFFu);
            env.data[off + 4u * i + 3u] = (uint8_t)((w >> 24) & 0xFFu);
        }
        for (unsigned ri = 0; ri < nrelocs; ++ri) {
            uint16_t rt = relocs[ri].rtype;
            env.data_relocs[env.num_data_relocs++] = RelocRec{
                off + relocs[ri].word_idx * 4u, relocs[ri].target_sid, 0,
                (uint8_t)(rt & 0xffu), REL_SYM, section, (uint8_t)(rt >> 8)};
            env.syms[relocs[ri].target_sid].is_referenced |= 4u;
        }
        if (max_align > env.custom_secs[cidx].align) env.custom_secs[cidx].align = max_align;
        if (!deferred_proto) env.syms[sid].val = (int64_t)(off + lbl_word * 4u);
        env.cdata_items[env.num_cdata_items++] = CustomDataItem{
            (unsigned)sid, off, total_bytes, max_align, 0u, cidx, {0, 0}};
        if (seen_end_label) {
            env.cdata_items[env.num_cdata_items++] = CustomDataItem{
                (unsigned)end_sid, UINT32_MAX, 0u, 1u, 0u, cidx, {0, 0}};
        }
        return true;
    }
    __device__ bool parse() {
        end_statement();
        if (p==len) return false;
        while (p<len) {
            if (take_kw(".weak") || take_kw(".globl") || take_kw(".global")) {
                bool is_weak = (text[p - 1] == 'k');
                if (!space()) return false;
                unsigned as = p;
                if (p >= len || !is_ident_start_ch((unsigned char)text[p])) return false;
                ++p;
                while (p < len && (is_ident_cont_ch((unsigned char)text[p]) || text[p] == '.')) ++p;
                unsigned an = p - as;
                if (!end_statement() || !take_kw(".set") || !space()) return false;
                unsigned as2 = p;
                if (p >= len || !is_ident_start_ch((unsigned char)text[p])) return false;
                ++p;
                while (p < len && (is_ident_cont_ch((unsigned char)text[p]) || text[p] == '.')) ++p;
                unsigned an2 = p - as2;
                if (an2 != an || !dev_streq(text + as, an, text + as2, an2)) return false;
                space();
                if (!take(",")) return false;
                space();
                unsigned ts = p;
                if (p >= len || !is_ident_start_ch((unsigned char)text[p])) return false;
                ++p;
                while (p < len && (is_ident_cont_ch((unsigned char)text[p]) || text[p] == '.')) ++p;
                unsigned tn = p - ts;
                if (!end_statement()) return false;
                unsigned t_off = save(ts, tn);
                if (t_off == UINT32_MAX) return false;
                uint64_t ah = fnv1a_hash(text + as, an);
                int sid = tu_find_sym(env, src, env.sym_hash, ah, text + as, an);
                if (sid >= 0) {
                    SymRec& sym = env.syms[sid];
                    if ((sym.kind != SYM_FUNC && sym.kind != SYM_VAR) ||
                        sym.is_defined || sym.is_tls || sym.asm_name_len) return false;
                    sym.is_alias = 1;
                    sym.alias_off = t_off;
                    sym.alias_len = tn;
                    sym.is_defined = 1;
                    sym.linkage = LINK_GLOBAL;
                    if (is_weak) sym.is_weak = 1;
                } else {
                    unsigned a_off = save(as, an);
                    if (a_off == UINT32_MAX) return false;
                    SymRec sym{};
                    sym.name_hash = ah;
                    sym.name_off = a_off;
                    sym.name_len = an;
                    sym.kind = SYM_FUNC;
                    sym.type_id = TID_VOID;
                    sym.linkage = LINK_GLOBAL;
                    sym.section = SEC_UNDEF;
                    sym.is_weak = is_weak ? 1 : 0;
                    sym.is_alias = 1;
                    sym.alias_off = t_off;
                    sym.alias_len = tn;
                    sym.is_defined = 1;
                    if (tu_add_sym(env, env.sym_hash, sym) < 0) return false;
                }
                continue;
            }
            if (take_kw(".pushsection")) {
                unsigned save_p = p;
                if (parse_btf_ids()) continue;
                p = save_p;
                if (parse_exec_pushsection()) continue;
                return false;
            }
            unsigned start, size;
            if (!take_kw(".section") || !space() || !section_name(start,size) || !size) return false;
            if (!is_safe_custom_sec(start, size, false)) return false;
            space();
            if (!take(",")) return false;
            space();
            bool strings = take("\"aMS\",%progbits,1") || take("\"aMS\",@progbits,1");
            if (!strings) {
                if (!take("\"a\"")) return false;
                space();
                if (take(",")) {
                    space();
                    if (!take("@progbits") && !take("%progbits")) return false;
                }
            }
            if (!end_statement()) return false;
            unsigned align=1;
            auto parse_align_dir = [&](unsigned& out_al) -> bool {
                if (take_kw(".balign")) {
                    unsigned a = 0;
                    if (!space() || !byte_value(a) || !a || (a & (a-1)) || !end_statement()) return false;
                    out_al = a;
                    return true;
                }
                if (take_kw(".p2align")) {
                    unsigned sh = 0;
                    if (!space() || !byte_value(sh) || sh > 7 || !end_statement()) return false;
                    out_al = 1u << sh;
                    return true;
                }
                return false;
            };
            if (p < len && text[p] == '.' && (p + 7 <= len && (dev_streq_cstr(text+p, 7, ".balign") || (p + 8 <= len && dev_streq_cstr(text+p, 8, ".p2align"))))) {
                if (!parse_align_dir(align)) return false;
            }
            unsigned name=save(start,size);
            if (name==UINT32_MAX) return false;
            uint16_t section=tu_get_or_add_custom_sec(env,src,name,size,false,true,false,align,true,strings);
            if (section<SEC_FIRST_CUSTOM) return false;
            do {
                if (p < len && text[p] == '.' && (p + 7 <= len && (dev_streq_cstr(text+p, 7, ".balign") || (p + 8 <= len && dev_streq_cstr(text+p, 8, ".p2align"))))) {
                    if (!parse_align_dir(align)) return false;
                }
                if (!record(section,align,strings)) return false;
                align=1;
            } while (!take_kw(".previous"));
            if (!end_statement()) return false;
        }
        return true;
    }
};

static __device__ __noinline__ bool try_emit_a64_module_asm_dev(
    TuEnv& env, const char* src, const char* text, unsigned len)
{
    return (env.compile_flags & CF_AARCH64) && A64ModuleAsm{env,src,text,len,0}.parse();
}
