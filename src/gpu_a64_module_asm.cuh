#pragma once
#include "gpu_a64_alt_parse.cuh"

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
    __device__ bool record(uint16_t section, unsigned align, bool strings) {
        if (!env.cdata_items || env.num_cdata_items>=env.max_cdata_items) return false;
        int label=symbol(section);
        space();
        if (label<0 || !take(":")) return false;
        end_statement(); // A directive can also follow ':' on the same line.
        unsigned size=0, start=0, value=0, first=env.num_data_relocs;
        bool string=take(".asciz");
        if (string) {
            if (!space() || !quoted(start,size) || !end_statement()) return false;
            ++size;
        } else if (strings) return false;
        else if (take(".byte")) {
            if (!space() || !byte_value(value) || !end_statement()) return false;
            size=1;
        } else {
            while (take(".long")) {
                if (!space() || env.num_data_relocs>=env.max_data_relocs) return false;
                int target=symbol(0);
                space();
                if (target<0 || !take("-")) return false;
                space();
                if (!take(".") || !end_statement()) return false;
                env.data_relocs[env.num_data_relocs++] =
                    RelocRec{size,(unsigned)target,0,R_X86_64_PC32,REL_SYM,section,0};
                env.syms[target].is_referenced |= 4u;
                size+=4;
            }
            if (!size) return false;
        }
        unsigned off=tu_alloc_data(env,size,align);
        if (env.storage_exhausted) return false;
        for (unsigned i=0; i<size; ++i)
            env.data[off+i]=string && i+1<size ? (uint8_t)text[start+i] : (uint8_t)value;
        for (unsigned i=first; i<env.num_data_relocs; ++i) env.data_relocs[i].offset+=off;
        env.syms[label].val=off;
        env.cdata_items[env.num_cdata_items++] = CustomDataItem{
            (unsigned)label,off,size,align,0,(uint16_t)(section-SEC_FIRST_CUSTOM),{0,0}};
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
    __device__ bool parse() {
        end_statement();
        if (p==len) return false;
        while (p<len) {
            if (take(".pushsection")) {
                if (!parse_btf_ids()) return false;
                continue;
            }
            unsigned start, size;
            if (!take(".section") || !space() || !quoted(start,size) || !size) return false;
            // Dotted names include reserved ELF sections processed by the
            // layout writer. Keep those under their dedicated handlers.
            if (!is_ident_start_ch((unsigned char)text[start])) return false;
            space();
            if (!take(",")) return false;
            space();
            bool strings=take("\"aMS\",%progbits,1");
            if (!strings && !take("\"a\"")) return false;
            if (!end_statement()) return false;
            unsigned align=1;
            if (take(".balign")) {
                if (!space() || !byte_value(align) || !align || (align & (align-1)) ||
                    !end_statement()) return false;
            }
            unsigned name=save(start,size);
            if (name==UINT32_MAX) return false;
            uint16_t section=tu_get_or_add_custom_sec(env,src,name,size,false,true,false,align,true,strings);
            if (section<SEC_FIRST_CUSTOM) return false;
            do {
                if (!record(section,align,strings)) return false;
                align=1;
            } while (!take(".previous"));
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
