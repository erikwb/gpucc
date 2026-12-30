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

        uint32_t words[64];
        unsigned nwords = 0;
        int num_lbl_pos[10];
        for (int i = 0; i < 10; ++i) num_lbl_pos[i] = -1;
        struct FwdFix { unsigned word_idx; uint8_t digit; };
        FwdFix fwd[16];
        unsigned nfwd = 0;

        bool sym_is_global = false;
        unsigned glb_s = 0, glb_n = 0;
        bool seen_label = false;
        unsigned lbl_s = 0, lbl_n = 0;
        unsigned lbl_word = 0;
        unsigned max_align = 4u;
        bool saw_pop = false;

        while (p < len) {
            if (take_kw(".popsection")) { saw_pop = true; break; }
            bool is_loc = take_kw(".local");
            if (is_loc || take_kw(".globl") || take_kw(".global")) {
                unsigned ns = 0, nn = 0;
                if (!space() || !read_ident(ns, nn) || !end_statement()) return false;
                glb_s = ns; glb_n = nn; sym_is_global = !is_loc;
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
                continue;
            }
            if (take_kw(".balign")) {
                unsigned al = 0;
                if (!space() || !byte_value(al) || al < 4 || (al & (al - 1)) || !end_statement()) return false;
                if (al > max_align) max_align = al;
                unsigned aw = al / 4u;
                while (nwords % aw) {
                    if (nwords >= 64) return false;
                    words[nwords++] = 0xd503201fu;
                }
                continue;
            }
            // Numeric local label `0:` .. `9:`
            if (p + 1 < len && text[p] >= '0' && text[p] <= '9') {
                unsigned q = p + 1;
                while (q < len && (text[q] == ' ' || text[q] == '\t')) ++q;
                if (q < len && text[q] == ':') {
                    uint8_t d = (uint8_t)(text[p] - '0');
                    p = q + 1;
                    end_statement();
                    num_lbl_pos[d] = (int)nwords;
                    // Resolve any pending forward branches to this digit
                    for (unsigned fi = 0; fi < nfwd; ++fi) {
                        if (fwd[fi].digit == d) {
                            int delta = (int)nwords - (int)fwd[fi].word_idx;
                            if (delta < -(1 << 18) || delta >= (1 << 18)) return false;
                            words[fwd[fi].word_idx] |= ((uint32_t)delta & 0x7ffffu) << 5;
                            fwd[fi].digit = 255;
                        }
                    }
                    continue;
                }
            }
            // Function label `<ident>:`
            if (has_label_ahead()) {
                if (seen_label || nwords != 0) return false;
                if (!read_ident(lbl_s, lbl_n)) return false;
                space();
                if (!take(":")) return false;
                end_statement();
                seen_label = true;
                lbl_word = nwords;
                continue;
            }

            // Instruction line
            if (!seen_label || nwords >= 64) return false;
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

            // Normalize tabs to single spaces for barrier check
            char norm[128];
            if (llen >= sizeof(norm)) return false;
            for (unsigned k = 0; k < llen; ++k) norm[k] = (line[k] == '\t') ? ' ' : line[k];
            norm[llen] = 0;

            uint32_t bw = a64_barrier(norm, llen, true);
            if (bw) { words[nwords++] = bw; continue; }

            // Parse mnemonic + operand substring
            unsigned mp = 0;
            while (mp < llen && norm[mp] != ' ') ++mp;
            const char* mn = norm;
            unsigned mln = mp;
            const char* ops = norm + mp;
            unsigned oln = llen - mp;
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
            if (mn_eq("mov")) {
                unsigned comma = 0;
                while (comma < oln && ops[comma] != ',') ++comma;
                if (comma >= oln) return false;
                unsigned rd = 0, rm = 0;
                if (!parse_xreg(ops, comma, true, rd) || !parse_xreg(ops + comma + 1, oln - comma - 1, true, rm))
                    return false;
                if (rd == 31u && rm == 31u) return false;
                if (rd == 31u || rm == 31u) words[nwords++] = 0x91000000u | (rm << 5) | rd;
                else words[nwords++] = 0xaa0003e0u | (rm << 16) | rd;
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
                unsigned rt = 0;
                const char* sreg = is_write ? a0 : a1;
                unsigned slen = is_write ? n0 : n1;
                const char* rstr = is_write ? a1 : a0;
                unsigned rlen = is_write ? n1 : n0;
                if (!parse_xreg(rstr, rlen, false, rt)) return false;
                char low_sreg[24];
                if (!slen || slen > sizeof(low_sreg)) return false;
                for (unsigned k = 0; k < slen; ++k) {
                    char c = sreg[k];
                    low_sreg[k] = (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
                }
                unsigned field = A64SysReg{low_sreg, slen, 0}.reg_field(is_write);
                if (!field) return false;
                words[nwords++] = (is_write ? 0xd5000000u : 0xd5200000u) | (field << 5) | rt;
                continue;
            }
            if (mn_eq("orr") || mn_eq("and") || mn_eq("bic")) {
                // `orr/and/bic xD, xN, #<expr>` (ARMv8 logical imm: Rd=31 is sp, Rn=31 is xzr)
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned c2 = c1 + 1;
                while (c2 < oln && ops[c2] != ',') ++c2;
                if (c2 >= oln) return false;
                unsigned rd = 0, rn = 0;
                if (!parse_xreg(ops, c1, true, rd) || !parse_xreg(ops + c1 + 1, c2 - c1 - 1, false, rn))
                    return false;
                const char* ims = ops + c2 + 1;
                unsigned imn = oln - c2 - 1;
                a64_trim_span(ims, imn);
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
            if (mn_eq("cbz") || mn_eq("cbnz")) {
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned rt = 0;
                if (!parse_xreg(ops, c1, false, rt)) return false;
                const char* tgt = ops + c1 + 1;
                unsigned tn = oln - c1 - 1;
                a64_trim_span(tgt, tn);
                if (tn != 2 || tgt[0] < '0' || tgt[0] > '9' || (tgt[1] != 'b' && tgt[1] != 'f')) return false;
                uint8_t d = (uint8_t)(tgt[0] - '0');
                uint32_t base = (mn_eq("cbz") ? 0xb4000000u : 0xb5000000u) | rt;
                if (tgt[1] == 'b') {
                    if (num_lbl_pos[d] < 0) return false;
                    int delta = num_lbl_pos[d] - (int)nwords;
                    if (delta < -(1 << 18) || delta >= (1 << 18)) return false;
                    words[nwords++] = base | (((uint32_t)delta & 0x7ffffu) << 5);
                } else {
                    if (nfwd >= 16) return false;
                    fwd[nfwd++] = {nwords, d};
                    words[nwords++] = base;
                }
                continue;
            }
            if (mn_eq("str") || mn_eq("ldr")) {
                // `str xT, [sp, #<imm9>]!` or `ldr xT, [sp], #<imm9>`
                unsigned c1 = 0;
                while (c1 < oln && ops[c1] != ',') ++c1;
                if (c1 >= oln) return false;
                unsigned rt = 0;
                if (!parse_xreg(ops, c1, false, rt)) return false;
                const char* mem = ops + c1 + 1;
                unsigned mn_len = oln - c1 - 1;
                a64_trim_span(mem, mn_len);
                if (mn_eq("str") && mn_len > 6 && dev_streq_cstr(mem, 4, "[sp,") && mem[mn_len - 1] == '!' && mem[mn_len - 2] == ']') {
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
                if (mn_eq("ldr") && mn_len > 6 && dev_streq_cstr(mem, 5, "[sp],")) {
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
            if (fwd[fi].digit != 255) return false;
        if (!env.cdata_items || env.num_cdata_items >= env.max_cdata_items) return false;

        uint64_t h = fnv1a_hash(text + lbl_s, lbl_n);
        int sid = tu_find_sym(env, src, env.sym_hash, h, text + lbl_s, lbl_n);
        bool is_glb = (glb_n == lbl_n && dev_streq(text + glb_s, glb_n, text + lbl_s, lbl_n)) ? sym_is_global : false;
        uint32_t code_bytes = (nwords - lbl_word) * 4u;
        bool deferred_proto = false;
        if (sid >= 0) {
            SymRec& s = env.syms[sid];
            if (s.kind != SYM_FUNC || s.is_defined || s.asm_name_len) return false;
            // Preserve a deferred prototype (`type_id == UINT32_MAX`, `val == didx`)
            // so `run_deferred_func_decl_dev` still parses its real C signature.
            if (s.type_id == UINT32_MAX) deferred_proto = true;
            s.linkage = is_glb ? LINK_GLOBAL : LINK_STATIC;
            s.section = section;
            s.is_defined = 1;
            s.retain_object = 1;
            s.elf_size = code_bytes;
        } else {
            // Mark `type_id = TID_VOID` so a subsequent C prototype upgrades it to
            // its exact signature (handling non-void/parameterized prototypes cleanly).
            SymRec s{};
            s.name_hash = h;
            s.name_off = save(lbl_s, lbl_n);
            if (s.name_off == UINT32_MAX) return false;
            s.name_len = lbl_n;
            s.kind = SYM_FUNC;
            s.type_id = TID_VOID;
            s.linkage = is_glb ? LINK_GLOBAL : LINK_STATIC;
            s.section = section;
            s.is_defined = 1;
            s.retain_object = 1;
            s.elf_size = code_bytes;
            sid = tu_add_sym(env, env.sym_hash, s);
            if (sid < 0) return false;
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
        if (max_align > env.custom_secs[cidx].align) env.custom_secs[cidx].align = max_align;
        if (!deferred_proto) env.syms[sid].val = (int64_t)(off + lbl_word * 4u);
        env.cdata_items[env.num_cdata_items++] = CustomDataItem{
            (unsigned)sid, off, total_bytes, max_align, 0u, cidx, {0, 0}};
        return true;
    }
    __device__ bool parse() {
        end_statement();
        if (p==len) return false;
        while (p<len) {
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
