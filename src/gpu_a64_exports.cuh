#pragma once
#include "common.cuh"

// AArch64 relative export records emitted as pairs of file-scope asm
// statements, followed by MODULE_INFO assertions and definitions.
namespace a64_exports {
struct Span { unsigned off,len; };
struct Entry { Span name,ns; unsigned flags; };
struct Info { Span name,value; };
struct Table { const char* strings; Entry* entries; Info* info; unsigned nentry,ninfo; };

constexpr unsigned max_entries=32768, max_info=32768, max_workers=256;
constexpr unsigned pool_size=8u<<20, record_size=4096, record_tokens=256;
constexpr unsigned hash_size=1u<<17, max_probes=128;

// One zeroed global allocation per TU. The caller may supply a half-open
// range of independently validated declarations between the two lists.
// Both endpoints must be zero when there is no such range.
struct ParseScratch {
    unsigned gap_first, gap_end;
    unsigned starts[max_entries+max_info+1], nentry,ninfo,used;
    unsigned slots[hash_size];
    Entry entries[max_entries];
    Info info[max_info];
    char strings[pool_size], work[max_workers][record_size];
};

namespace detail {
struct Text { const char* p; unsigned n; };

__device__ inline bool same(Text a, Text b) {
    return dev_streq(a.p,a.n,b.p,b.n);
}

__device__ inline unsigned hex(char c) {
    if (c>='0' && c<='9') return c-'0';
    if (c>='a' && c<='f') return c-'a'+10;
    if (c>='A' && c<='F') return c-'A'+10;
    return 16;
}

// 'p' points just past a backslash. Numeric escapes must fit a byte.
// An embedded NUL invalidates both a basic asm string and MODULE_INFO.
__device__ inline bool escape(const char*& p, const char* end, char& out) {
    if (p==end) return false;
    char c=*p++;
    switch (c) {
        case '\\': case '"': case '\'': case '?': out=c; return true;
        case 'a': out='\a'; return true;
        case 'b': out='\b'; return true;
        case 'f': out='\f'; return true;
        case 'n': out='\n'; return true;
        case 'r': out='\r'; return true;
        case 't': out='\t'; return true;
        case 'v': out='\v'; return true;
    }
    unsigned v=0;
    if (c=='x') {
        if (p==end || hex(*p)==16) return false;
        while (p<end && hex(*p)<16) {
            v=v*16+hex(*p++);
            if (v>255) return false;
        }
    } else {
        if (c<'0' || c>'7') return false;
        v=c-'0';
        for (unsigned i=1; i<3 && p<end && *p>='0' && *p<='7'; ++i)
            v=v*8+(*p++-'0');
    }
    out=char(v);
    return v && v<=255;
}

struct Tokens {
    const TokenStreamSoA& ts;
    unsigned i,end;
    char* buf;
    unsigned used;

    __device__ bool take(unsigned kind) {
        if (i>=end || ts.d_kind[i]!=kind) return false;
        ++i;
        return true;
    }
    __device__ bool token(unsigned kind, Text& t) {
        if (!take(kind)) return false;
        unsigned off=ts.d_off[i-1], len=ts.d_len[i-1];
        if (!len || len>record_size || off>ts.src_size || len>ts.src_size-off) return false;
        t={ts.d_src+off,len};
        return true;
    }
    __device__ bool word(unsigned kind, const char* s) {
        Text t;
        return token(kind,t) && dev_streq_cstr(t.p,t.n,s);
    }
    __device__ bool literal(Text& t) {
        unsigned start=used;
        do {
            Text raw;
            if (!token(TK_STR,raw) || raw.n<2 || raw.p[0]!='"' || raw.p[raw.n-1]!='"') return false;
            const char *p=raw.p+1, *stop=raw.p+raw.n-1;
            while (p<stop) {
                char c=*p++;
                if (!c || c=='"' || c=='\n' || c=='\r' || used==record_size) return false;
                if (c=='\\' && !escape(p,stop,c)) return false;
                buf[used++]=c;
            }
        } while (i<end && ts.d_kind[i]==TK_STR);
        t={buf+start,used-start};
        return true;
    }
    __device__ bool assembly(Text& t) {
        return take(TK_ASM) && take(TK_LPAREN) && literal(t) && take(TK_RPAREN) && take(TK_SEMI);
    }
    __device__ bool attribute(const char* name) {
        return take(TK_ATTRIBUTE) && take(TK_LPAREN) && take(TK_LPAREN) && word(TK_IDENT,name);
    }
    __device__ bool close_attr() { return take(TK_RPAREN) && take(TK_RPAREN); }
};

struct Asm {
    const char *p,*end;
    __device__ explicit Asm(Text t):p(t.p),end(t.p+t.n) {}
    __device__ bool take(const char* s) {
        while (*s) if (p==end || *p++!=*s++) return false;
        return true;
    }
    __device__ bool match(Text s) {
        if (unsigned(end-p)<s.n || !dev_streq(p,s.n,s.p,s.n)) return false;
        p+=s.n;
        return true;
    }
    __device__ bool space() {
        const char* start=p;
        while (p<end && (*p==' ' || *p=='\t')) ++p;
        return p!=start;
    }
    __device__ bool line() {
        space();
        if (p==end || (*p!='\n' && *p!=';')) return false;
        ++p;
        space();
        return true;
    }
    __device__ bool previous() {
        if (!take(".previous")) return false;
        space();
        return p==end || (line() && p==end);
    }
    __device__ bool section(const char* prefix, Text name) {
        space();
        if (!take(".section") || !space() || !take(prefix) || !match(name) || !take("\",")) return false;
        space();
        return take("\"a\"") && line();
    }
    __device__ bool label(const char* prefix, Text name) {
        return take(prefix) && match(name) && take(":") && line();
    }
    __device__ bool relative(const char* prefix, Text name) {
        if (!take(".long") || !space() || !take(prefix) || !match(name)) return false;
        space();
        if (!take("-")) return false;
        space();
        return take(".") && line();
    }
    __device__ bool symbols(Text& name, Text& ns) {
        space();
        if (!take(".section") || !space() || !take("\"__ksymtab_strings\",\"aMS\",%progbits,1") ||
            !line() || !take("__kstrtab_") || p==end || !is_ident_start_ch(*p)) return false;
        const char* start=p++;
        while (p<end && is_ident_cont_ch(*p)) ++p;
        name={start,unsigned(p-start)};
        if (!take(":") || !line() || !take(".asciz") || !space() || !take("\"") || !match(name) ||
            !take("\"") || !line() || !label("__kstrtabns_",name) ||
            !take(".asciz") || !space() || !take("\"")) return false;
        start=p;
        while (p<end && *p!='"') {
            if ((unsigned char)*p<32 || *p=='\\') return false;
            ++p;
        }
        ns={start,unsigned(p-start)};
        return take("\"") && line() && take(".previous") && line() &&
            section("\"___ksymtab+",name) && take(".balign") && space() && take("4") && line() &&
            label("__ksymtab_",name) && relative("",name) && relative("__kstrtab_",name) &&
            relative("__kstrtabns_",name) && previous();
    }
    __device__ bool flags(Text name, unsigned& value) {
        if (!section("\"___kflagstab+",name) || !label("__flags_",name) || !take(".byte") || !space())
            return false;
        unsigned base=10;
        if (end-p>=2 && p[0]=='0') {
            if (p[1]=='x' || p[1]=='X') { base=16; p+=2; }
            else if (is_digit_ch(p[1])) return false;
        }
        const char* start=p;
        value=0;
        while (p<end && hex(*p)<base) {
            value=value*base+hex(*p++);
            if (value>255) return false;
        }
        return p!=start && line() && previous();
    }
};

__device__ inline bool modinfo(Tokens& c, Text& name, Text& value) {
    Text arg,check,msg,section;
    if (!c.take(TK_STATIC_ASSERT) || !c.take(TK_LPAREN) || !c.take(TK_SIZEOF) || !c.take(TK_LPAREN) ||
        !c.literal(arg) || !c.take(TK_RPAREN) || !c.take(TK_MINUS) || !c.word(TK_INT,"1") ||
        !c.take(TK_EQ) || !c.take(TK_BUILTIN_STRLEN) || !c.take(TK_LPAREN) || !c.literal(check) ||
        !same(arg,check) || !c.take(TK_RPAREN) || !c.take(TK_COMMA) || !c.literal(msg) ||
        !c.take(TK_RPAREN) || !c.take(TK_SEMI) || !c.take(TK_STATIC) || !c.take(TK_CONST) ||
        !c.take(TK_CHAR_KW) || !c.token(TK_IDENT,name) || !c.take(TK_LBRACK) || !c.take(TK_RBRACK) ||
        !c.attribute("__used__") || !c.close_attr() || !c.attribute("__section__") ||
        !c.take(TK_LPAREN) || !c.literal(section) || !dev_streq_cstr(section.p,section.n,".modinfo") ||
        !c.take(TK_RPAREN) || !c.close_attr() || !c.attribute("__aligned__") || !c.take(TK_LPAREN) ||
        !c.word(TK_INT,"1") || !c.take(TK_RPAREN) || !c.close_attr() || !c.take(TK_ASSIGN) ||
        !c.literal(value) || !c.take(TK_SEMI)) return false;
    if (!is_ident_start_ch(name.p[0])) return false;
    for (unsigned j=1; j<name.n; ++j) if (!is_ident_cont_ch(name.p[j])) return false;
    unsigned n=0;
    while (n<value.n && value.p[n]!='=') {
        char ch=value.p[n++];
        if (!is_ident_cont_ch(ch) && ch!='.' && ch!='-') return false;
    }
    if (!n || n==value.n || !same({value.p+n+1,value.n-n-1},arg)) return false;
    Asm m(msg);
    return m.take("MODULE_INFO(") && m.match({value.p,n}) &&
        m.take(", ...) contains embedded NUL byte") && m.p==m.end;
}

// Both record types have exactly two C statements. Index their boundaries
// once in source order. Each worker must subsequently consume its entire
// slice, including both semicolons. Never walk past this TU's final EOF.
__device__ inline bool index_records(const TokenStreamSoA& ts, unsigned first, ParseScratch& s) {
    if (!ts.d_kind || !ts.d_off || !ts.d_len || !ts.d_src || first>=ts.total_tokens ||
        ts.d_kind[first]!=TK_ASM || ts.d_kind[ts.total_tokens-1]!=TK_EOF) return false;
    unsigned end=ts.total_tokens-1, i=first;
    if ((s.gap_first || s.gap_end) &&
        (s.gap_first<=first || s.gap_first>=s.gap_end || s.gap_end>=end ||
         ts.d_kind[s.gap_end]!=TK_STATIC_ASSERT)) return false;
    unsigned limit=s.gap_end ? s.gap_first : end;
    while (i<end) {
        if (i==s.gap_first && s.gap_end) {
            i=s.gap_end;
            limit=end;
        }
        unsigned start=i;
        if (ts.d_kind[i]==TK_ASM) {
            if (s.ninfo || s.nentry==max_entries) return false;
            ++s.nentry;
        } else if (ts.d_kind[i]==TK_STATIC_ASSERT) {
            if (limit!=end || s.ninfo==max_info) return false;
            ++s.ninfo;
        } else return false;
        s.starts[s.nentry+s.ninfo-1]=start;
        for (unsigned k=0; k<2; ++k) {
            do {
                if (i==limit || i-start==record_tokens) return false;
            } while (ts.d_kind[i++]!=TK_SEMI);
        }
    }
    s.starts[s.nentry+s.ninfo]=end;
    return true;
}

__device__ inline Span save(char* pool, unsigned off, Text t) {
    for (unsigned i=0; i<t.n; ++i) pool[off+i]=t.p[i];
    pool[off+t.n]=0;
    return {off,t.n};
}

__device__ inline bool record(const TokenStreamSoA& ts, ParseScratch& s, unsigned id, unsigned worker) {
    unsigned end=(s.gap_end && id+1==s.nentry) ? s.gap_first : s.starts[id+1];
    Tokens c{ts,s.starts[id],end,s.work[worker],0};
    Text name,data;
    unsigned flags=0;
    if (id<s.nentry) {
        Text a,b;
        if (!c.assembly(a) || !c.assembly(b) || !Asm(a).symbols(name,data) ||
            !Asm(b).flags(name,flags)) return false;
    } else if (!modinfo(c,name,data)) return false;
    if (c.i!=end) return false;
    unsigned size=name.n+data.n+2;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    unsigned off=atomicAdd(&s.used,size);
#else
    unsigned off=s.used;
    s.used+=size;
#endif
    if (off>pool_size-size) return false;
    Span key=save(s.strings,off,name);
    Span value=save(s.strings,off+name.n+1,data);
    if (id<s.nentry) s.entries[id]={key,value,flags};
    else s.info[id-s.nentry]={key,value};
    return true;
}

__device__ inline Span name_of(const ParseScratch& s, unsigned id) {
    return id<s.nentry ? s.entries[id].name : s.info[id-s.nentry].name;
}

// Entries and definitions share one symbol namespace. All spans have
// already been written before any worker consults a competing slot.
__device__ inline bool unique(ParseScratch& s, unsigned id) {
    Span key=name_of(s,id);
    const char* p=s.strings+key.off;
    unsigned h=unsigned(fnv1a_hash(p,key.len));
    for (unsigned probe=0; probe<max_probes; ++probe) {
        unsigned& slot=s.slots[(h+probe)&(hash_size-1)];
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        unsigned old=atomicCAS(&slot,0u,id+1);
#else
        unsigned old=slot;
        if (!old) slot=id+1;
#endif
        if (!old) return true;
        Span other=name_of(s,old-1);
        if (dev_streq(p,key.len,s.strings+other.off,other.len)) return false;
    }
    return false;
}

// An external or static object cannot also be one of the generated labels.
// Check after all insertions so this works in either source order.
__device__ inline bool conflicts(const ParseScratch& s, unsigned id) {
    Span key=name_of(s,id);
    const char* p=s.strings+key.off;
    if (key.len<=8 || p[0]!='_' || p[1]!='_') return false;
    unsigned n=0;
    if (dev_streq_cstr(p,8,"__flags_")) n=8;
    else if (key.len>10 && (dev_streq_cstr(p,10,"__ksymtab_") ||
                            dev_streq_cstr(p,10,"__kstrtab_"))) n=10;
    else if (key.len>12 && dev_streq_cstr(p,12,"__kstrtabns_")) n=12;
    else return false;
    unsigned h=unsigned(fnv1a_hash(p+n,key.len-n));
    for (unsigned probe=0; probe<max_probes; ++probe) {
        unsigned slot=s.slots[(h+probe)&(hash_size-1)];
        if (!slot) break;
        if (slot<=s.nentry) {
            Span other=s.entries[slot-1].name;
            if (dev_streq(p+n,key.len-n,s.strings+other.off,other.len)) return true;
        }
    }
    return false;
}

__device__ inline Table result(ParseScratch& s) {
    return {s.strings,s.entries,s.info,s.nentry,s.ninfo};
}
} // namespace detail

// Single-thread entry point. A failed parse never publishes partial output.
__device__ inline bool parse(const TokenStreamSoA& ts, unsigned first, Table& t, ParseScratch& s) {
    t={};
    if (!detail::index_records(ts,first,s)) return false;
    for (unsigned i=0; i<s.nentry+s.ninfo; ++i)
        if (!detail::record(ts,s,i,0) || !detail::unique(s,i)) return false;
    for (unsigned i=0; i<s.nentry+s.ninfo; ++i)
        if (detail::conflicts(s,i)) return false;
    t=detail::result(s);
    return true;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
// All threads of a single 1D block participate. The table and scratch
// must be shared by the block. Only thread zero publishes the result.
__device__ inline bool parse_block(const TokenStreamSoA& ts, unsigned first, Table& t, ParseScratch& s) {
    unsigned lane=threadIdx.x, workers=blockDim.x;
    if (blockDim.y!=1 || blockDim.z!=1) return false;
    if (!lane) t={};
    if (__syncthreads_or(!lane && (workers>max_workers || !detail::index_records(ts,first,s))))
        return false;
    bool failed=false;
    for (unsigned i=lane; i<s.nentry+s.ninfo; i+=workers)
        if (!detail::record(ts,s,i,lane)) { failed=true; break; }
    if (__syncthreads_or(failed)) return false;
    for (unsigned i=lane; i<s.nentry+s.ninfo; i+=workers)
        if (!detail::unique(s,i)) { failed=true; break; }
    if (__syncthreads_or(failed)) return false;
    for (unsigned i=lane; i<s.nentry+s.ninfo; i+=workers)
        if (detail::conflicts(s,i)) { failed=true; break; }
    if (__syncthreads_or(failed)) return false;
    if (!lane) t=detail::result(s);
    __syncthreads();
    return true;
}
#endif
} // namespace a64_exports
