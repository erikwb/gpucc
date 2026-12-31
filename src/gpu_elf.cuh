#pragma once
#include "gpu_elf_format.cuh"
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"
#include "gpu_a64_bug.cuh"
#include "gpu_a64_jump.cuh"

// ============================================================
// Parallel GPU ELF64 Relocatable Object (.o) Builder
// ============================================================
// Emits standard Linux x86-64 ELF64 `.o` object files directly in GPU VRAM!
// Supports arbitrary __attribute__((section("..."))) custom sections (code, rodata,
// data, nobits), STB_WEAK, __attribute__((alias("..."))), and per-section .rela.<sec>!
//
// Fully Parallel 3-Stage Architecture (256-thread/TU + 82-SM Warp-Per-Function):
//   Stage 1 (k_elf_layout_tus <<<num_tus, 256>>>):
//     256-thread parallel function layout + reloc-offset scan, parallel custom data relocs,
//     and fused single-pass parallel symbol/strtab counting + alias resolution.
//   Stage 2A (k_elf_emit_tus <<<num_tus, 256>>>):
//     256-thread parallel .symtab + .strtab + sym_map via packed block prefix sum
//     with aligned 64-bit stores (3x STG.E.64 per Sym/Rela instead of 24 byte stores!),
//     parallel .rela.data, and vectorized 128-bit uint4 .rodata/.data copies.
//   Stage 2B (k_elf_emit_funcs <<<(num_jobs+3)/4, 128>>>):
//     Global 82-SM 1-warp-per-function coalesced machine code copy & .rela.text emission.

// Base section indices (custom sections sit at 5 .. 5+nc-1)
enum ElfSecIdx : uint16_t {
    ELF_SHN_UNDEF  = 0,
    ELF_SEC_TEXT   = 1,
    ELF_SEC_RODATA = 2,
    ELF_SEC_DATA   = 3,
    ELF_SEC_BSS    = 4,
};

struct ElfOutputDesc {
    uint32_t out_off;           // byte offset in d_elf_buf (always 16B aligned!)
    uint32_t out_size;          // exact byte length of this TU's .o file (multiple of 16B!)
    uint32_t text_size;
    uint32_t text_reloc_count;
    uint32_t data_reloc_count;
    uint32_t sym_local_cnt;     // 5 + nc + STB_LOCAL symbols
    uint32_t sym_total_cnt;     // total ELF64 symbols
    uint32_t strtab_size;       // exact .strtab byte size
    uint32_t text_off;          // offset of .text within TU's ELF buffer
    uint32_t relat_off;         // offset of .rela.text within TU's ELF buffer
    uint32_t has_cust_exec;     // non-zero if TU has functions in custom sections
    uint32_t expression_exhausted;

    bool expression_failed(uint32_t tu) const {
        if (!expression_exhausted) return false;
        fprintf(stderr, "gpucc: TU %u expression nesting capacity exceeded\n", tu);
        return true;
    }
};

// ============================================================
// Warp & 256-Thread Block Collective Primitives
// ============================================================
__device__ __forceinline__ uint32_t elf_warp_inc_sum(uint32_t v) {
    uint32_t lane = threadIdx.x & 31u;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= (uint32_t)off) v += n;
    }
    return v;
}

__device__ __forceinline__ uint32_t elf_warp_reduce_sum(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t elf_warp_reduce_max(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t n = __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (n > v) v = n;
    }
    return v;
}

// 256-thread (8-warp) exclusive prefix sum; caller must __syncthreads() before reusing s_warp
__device__ __forceinline__ uint32_t elf_block_exc_sum_256(
    uint32_t v, uint32_t* s_warp, uint32_t& block_total)
{
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wid  = threadIdx.x >> 5;
    uint32_t inc  = elf_warp_inc_sum(v);
    if (lane == 31u) s_warp[wid] = inc;
    __syncthreads();
    if (wid == 0u) {
        uint32_t wv = (lane < 8u) ? s_warp[lane] : 0u;
        uint32_t wi = elf_warp_inc_sum(wv);
        if (lane < 8u) s_warp[lane] = wi;
    }
    __syncthreads();
    uint32_t w_off = (wid > 0u) ? s_warp[wid - 1u] : 0u;
    block_total = s_warp[7];
    return (inc - v) + w_off;
}

// Aligned 64-bit writers (3x STG.E.64 instead of 24x packed byte stores!)
__device__ __forceinline__ void elf_write_sym_64(
    Elf64_Sym_Dev* base, uint32_t idx,
    uint32_t st_name, uint8_t st_info, uint8_t st_other, uint16_t st_shndx,
    uint64_t st_value, uint64_t st_size)
{
    uint64_t* dst64 = (uint64_t*)(base + idx);
    uint64_t w0 = (uint64_t)st_name
                | ((uint64_t)st_info  << 32)
                | ((uint64_t)st_other << 40)
                | ((uint64_t)st_shndx << 48);
    dst64[0] = w0;
    dst64[1] = st_value;
    dst64[2] = st_size;
}

__device__ __forceinline__ void elf_write_rela_64(
    Elf64_Rela_Dev* base, uint32_t idx,
    uint64_t r_offset, uint64_t r_info, int64_t r_addend)
{
    uint64_t* dst64 = (uint64_t*)(base + idx);
    dst64[0] = r_offset;
    dst64[1] = r_info;
    dst64[2] = (uint64_t)r_addend;
}

__device__ __forceinline__ uint32_t elf_reloc_type(const RelocRec& r, uint32_t flags) {
    if (!(flags & CF_AARCH64)) return r.type;
    if (r.type_hi) return (uint32_t(r.type_hi) << 8) | r.type;
    // Global initializer relocations use the shared frontend representation.
    if (r.type == R_X86_64_64) return 257;  // ABS64
    if (r.type == R_X86_64_PC32) return 261; // PREL32
    return 258; // ABS32
}

__device__ __forceinline__ void elf_resolve_reloc(
    const RelocRec& rr, const uint32_t* __restrict__ sym_map,
    uint32_t& elf_sym, int64_t& addend, uint32_t limit, uint32_t* failed, unsigned tu)
{
    elf_sym = 0;
    addend = rr.addend;
    if (rr.target_kind == REL_SYM) {
        if (rr.target_id < limit) elf_sym = sym_map[rr.target_id];
    } else if (rr.target_kind == REL_RODATA) {
        elf_sym = ELF_SEC_RODATA;
        addend += (int64_t)rr.target_id;
    } else if (rr.target_kind == REL_DATA) {
        elf_sym = ELF_SEC_DATA;
        addend += (int64_t)rr.target_id;
    } else if (rr.target_kind == REL_BSS) {
        elf_sym = ELF_SEC_BSS;
        addend += (int64_t)rr.target_id;
    }
    // No symbolic AArch64 relocation emitted here has absolute-zero
    // semantics. A missing symbol map entry would silently target zero.
    if (failed && !elf_sym) atomicMin(failed,tu);
}

// Vectorized 128-bit / 32-bit block copy (handles arbitrary src/dst alignment safely!)
__device__ __forceinline__ void elf_copy_block(
    uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, uint32_t len)
{
    if (len == 0u) return;
    uint32_t tid = threadIdx.x;
    uint32_t bsz = blockDim.x;
    if ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
        uint32_t n16 = len >> 4;
        uint4* d4 = (uint4*)dst;
        const uint4* s4 = (const uint4*)src;
        for (uint32_t i = tid; i < n16; i += bsz) d4[i] = s4[i];
        uint32_t rem = n16 << 4;
        for (uint32_t i = rem + tid; i < len; i += bsz) dst[i] = src[i];
    } else if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0u) {
        uint32_t n4 = len >> 2;
        uint32_t* d1 = (uint32_t*)dst;
        const uint32_t* s1 = (const uint32_t*)src;
        for (uint32_t i = tid; i < n4; i += bsz) d1[i] = s1[i];
        uint32_t rem = n4 << 2;
        for (uint32_t i = rem + tid; i < len; i += bsz) dst[i] = src[i];
    } else if (((uintptr_t)dst & 3u) == 0u) {
        uint32_t n4 = len >> 2;
        uint32_t* d1 = (uint32_t*)dst;
        for (uint32_t i = tid; i < n4; i += bsz) {
            const uint8_t* p = src + (i << 2);
            d1[i] = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
                  | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        }
        uint32_t rem = n4 << 2;
        for (uint32_t i = rem + tid; i < len; i += bsz) dst[i] = src[i];
    } else {
        for (uint32_t i = tid; i < len; i += bsz) dst[i] = src[i];
    }
}

// Vectorized 32-lane warp copy (dst is always 16B-aligned for .text functions!)
__device__ __forceinline__ void elf_copy_warp(
    uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, uint32_t len, uint32_t lane)
{
    if (len == 0u) return;
    if ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
        uint32_t n16 = len >> 4;
        uint4* d4 = (uint4*)dst;
        const uint4* s4 = (const uint4*)src;
        for (uint32_t i = lane; i < n16; i += 32u) d4[i] = s4[i];
        uint32_t rem = n16 << 4;
        for (uint32_t i = rem + lane; i < len; i += 32u) dst[i] = src[i];
    } else if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0u) {
        uint32_t n4 = len >> 2;
        uint32_t* d1 = (uint32_t*)dst;
        const uint32_t* s1 = (const uint32_t*)src;
        for (uint32_t i = lane; i < n4; i += 32u) d1[i] = s1[i];
        uint32_t rem = n4 << 2;
        for (uint32_t i = rem + lane; i < len; i += 32u) dst[i] = src[i];
    } else if (((uintptr_t)dst & 3u) == 0u) {
        uint32_t n4 = len >> 2;
        uint32_t* d1 = (uint32_t*)dst;
        for (uint32_t i = lane; i < n4; i += 32u) {
            const uint8_t* p = src + (i << 2);
            d1[i] = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
                  | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        }
        uint32_t rem = n4 << 2;
        for (uint32_t i = rem + lane; i < len; i += 32u) dst[i] = src[i];
    } else {
        for (uint32_t i = lane; i < len; i += 32u) dst[i] = src[i];
    }
}

// ============================================================
// Run once for sizing and once to write the exact same ELF layout. A patch
// table has SHF_LINK_ORDER, so each input code section needs its own table.
#include "gpu_a64_dwarf.cuh"

struct A64Sections {
    uint32_t pos, names, count;
    uint8_t* out;
    char* strings;
    Elf64_Shdr_Dev* headers;
    unsigned jump_rela = 0, jump_count = 0, alt_off = 0, alt_rela = 0, alt_count = 0, ex_count = 0, kvm_ex_count = 0;
    bool rt_overflow = false;

    __device__ uint32_t name(const char* s) {
        unsigned off = names;
        do {
            if (strings) strings[names] = *s;
            ++names;
        } while (*s++);
        return off;
    }
    __device__ uint32_t name_prefixed(const char* prefix, const char* s, unsigned n) {
        unsigned off = names;
        while (*prefix) {
            if (strings) strings[names] = *prefix;
            ++names;
            ++prefix;
        }
        for (unsigned i = 0; i < n; ++i) {
            if (strings) strings[names] = s[i];
            ++names;
        }
        if (strings) strings[names] = '\0';
        ++names;
        return off;
    }
    // Each writable static key record contains two PREL32 offsets and
    // one PREL64 key. The latter carries the branch bit in its addend.
    __device__ void jump_table(const TuEnv& env, const TuDesc& td, const FuncJob* jobs, unsigned symtab) {
        static constexpr unsigned MAX_RT_SECS = 32;
        uint32_t rt_off[MAX_RT_SECS];
        uint32_t rt_len[MAX_RT_SECS];
        uint32_t rt_cnt[MAX_RT_SECS];
        unsigned rt_n = 0;
        for (unsigned i=0; i<td.func_count; ++i)
            for (unsigned id=jobs[td.func_start+i].jump_head; id; id=a64_jump_site(env,id).next) {
                const A64JumpSite& site = a64_jump_site(env,id);
                unsigned cap = site.capability;
                if (cap & 0x100000u) {
                    const char* nm = env.asm_text + site.key;
                    unsigned nl = site.addend;
                    unsigned k = 0;
                    for (; k < rt_n; ++k) {
                        if (rt_len[k] == nl && dev_streq(env.asm_text + rt_off[k], nl, nm, nl)) {
                            ++rt_cnt[k];
                            break;
                        }
                    }
                    if (k == rt_n) {
                        if (rt_n < MAX_RT_SECS) {
                            rt_off[rt_n] = site.key;
                            rt_len[rt_n] = nl;
                            rt_cnt[rt_n] = 1;
                            ++rt_n;
                        } else {
                            rt_overflow = true;
                        }
                    }
                } else if (cap & 0x80000u) ++kvm_ex_count;
                else if (cap & 0x40000u) ++ex_count;
                else if (cap) ++alt_count;
                else ++jump_count;
            }
        for (unsigned r = 0; r < rt_n; ++r) {
            const char* nm = env.asm_text + rt_off[r];
            unsigned nl = rt_len[r];
            unsigned cnt = rt_cnt[r];
            unsigned table = name_prefixed("", nm, nl);
            unsigned rela = name_prefixed(".rela", nm, nl);
            pos = (pos + 3u) & ~3u;
            unsigned r_rela = (pos + 4u * cnt + 7u) & ~7u;
            if (out) {
                headers[count] = {table, 1, 2, 0, pos, 4u * cnt, 0, 0, 1, 0};
                headers[count + 1] = {rela, 4, 0x40, 0, r_rela, 24u * cnt, symtab, count, 8, 24};
                auto dst = (Elf64_Rela_Dev*)(out + r_rela);
                unsigned j = 0;
                for (unsigned i = 0; i < td.func_count; ++i) {
                    const FuncJob& job = jobs[td.func_start + i];
                    for (unsigned id = job.jump_head; id; id = a64_jump_site(env, id).next) {
                        const A64JumpSite& site = a64_jump_site(env, id);
                        if (!(site.capability & 0x100000u)) continue;
                        if (site.addend != nl || !dev_streq(env.asm_text + site.key, nl, nm, nl)) continue;
                        uint64_t sec = env.syms[job.sym_id].section;
                        elf_write_rela_64(dst, j, 4u * j, (sec << 32) | 261, job.text_sec_off + site.pc);
                        ++j;
                    }
                }
            }
            count += 2;
            pos = r_rela + 24u * cnt;
        }
        if (kvm_ex_count) {
            unsigned table=name("__kvm_ex_table"), rela=name(".rela__kvm_ex_table");
            pos=(pos+7u)&~7u;
            unsigned kex_rela=(pos+8u*kvm_ex_count+7u)&~7u;
            if (out) {
                headers[count]={table,1,2,0,pos,8u*kvm_ex_count,0,0,8,0};
                headers[count+1]={rela,4,0x40,0,kex_rela,48u*kvm_ex_count,symtab,count,8,24};
                auto dst=(Elf64_Rela_Dev*)(out+kex_rela);
                unsigned j=0;
                for (unsigned i=0; i<td.func_count; ++i) {
                    const FuncJob& job=jobs[td.func_start+i];
                    for (unsigned id=job.jump_head; id; id=a64_jump_site(env,id).next) {
                        const A64JumpSite& site=a64_jump_site(env,id);
                        if (!(site.capability & 0x80000u)) continue;
                        uint64_t sec=env.syms[job.sym_id].section;
                        elf_write_rela_64(dst,2*j,8u*j,(sec<<32)|261,job.text_sec_off+site.pc);
                        elf_write_rela_64(dst,2*j+1,8u*j+4,(sec<<32)|261,job.text_sec_off+site.target);
                        ++j;
                    }
                }
            }
            count+=2;
            pos=kex_rela+48u*kvm_ex_count;
        }
        if (ex_count) {
            unsigned table=name("__ex_table"), rela=name(".rela__ex_table");
            pos=(pos+3u)&~3u;
            unsigned ex_rela=(pos+12*ex_count+7u)&~7u;
            if (out) {
                headers[count]={table,1,2,0,pos,12u*ex_count,0,0,4,0};
                headers[count+1]={rela,4,0x40,0,ex_rela,48u*ex_count,symtab,count,8,24};
                auto dst=(Elf64_Rela_Dev*)(out+ex_rela);
                unsigned j=0;
                for (unsigned i=0; i<td.func_count; ++i) {
                    const FuncJob& job=jobs[td.func_start+i];
                    for (unsigned id=job.jump_head; id; id=a64_jump_site(env,id).next) {
                        const A64JumpSite& site=a64_jump_site(env,id);
                        if (!(site.capability & 0x40000u)) continue;
                        uint64_t sec=env.syms[job.sym_id].section;
                        elf_write_rela_64(dst,2*j,12*j,(sec<<32)|261,job.text_sec_off+site.pc);
                        elf_write_rela_64(dst,2*j+1,12*j+4,(sec<<32)|261,job.text_sec_off+site.target);
                        ((uint32_t*)(out+pos))[3*j+2]=(site.capability & 0xffffu) | ((site.addend & 0xffffu)<<16);
                        ++j;
                    }
                }
            }
            count+=2;
            pos=ex_rela+48*ex_count;
        }
        if (alt_count) {
            unsigned table=name(".altinstructions"), rela=name(".rela.altinstructions");
            pos=(pos+3u)&~3u;
            alt_off=pos;
            alt_rela=(pos+12*alt_count+7u)&~7u;
            if (out) {
                headers[count]={table,1,2,0,pos,12u*alt_count,0,0,1,0};
                headers[count+1]={rela,4,0x40,0,alt_rela,48u*alt_count,symtab,count,8,24};
                auto dst=(Elf64_Rela_Dev*)(out+alt_rela);
                unsigned j=0;
                for (unsigned i=0; i<td.func_count; ++i) {
                    const FuncJob& job=jobs[td.func_start+i];
                    for (unsigned id=job.jump_head; id; id=a64_jump_site(env,id).next) {
                        const A64JumpSite& site=a64_jump_site(env,id);
                        if (!site.capability || (site.capability & 0x1c0000u)) continue;
                        uint64_t sec=env.syms[job.sym_id].section;
                        elf_write_rela_64(dst,2*j,12*j,(sec<<32)|261,job.text_sec_off+site.pc);
                        if (site.capability & 0x10000u) {
                            elf_write_rela_64(dst,2*j+1,12*j+4,(sec<<32)|261,job.text_sec_off+site.alt_pc);
                            ((uint32_t*)(out+pos))[3*j+2]=(site.capability & 0xffffu) |
                                ((uint32_t)site.orig_len<<16) | ((uint32_t)site.alt_len<<24);
                        } else {
                            elf_write_rela_64(dst,2*j+1,12*j+4,((uint64_t)site.key<<32)|261,0);
                            // u16 cap, u8 original length, u8 replacement length.
                            ((uint32_t*)(out+pos))[3*j+2]=(site.capability & 0xffffu) |
                                ((uint32_t)(site.orig_len ? site.orig_len : 4u)<<16);
                        }
                        ++j;
                    }
                }
            }
            count+=2;
            pos=alt_rela+48*alt_count;
        }
        if (!jump_count) return;
        unsigned table=name("__jump_table"), rela=name(".rela__jump_table");
        pos=(pos+7u)&~7u;
        jump_rela=pos+16*jump_count;
        if (out) {
            headers[count]={table,1,3,0,pos,16u*jump_count,0,0,8,0};
            headers[count+1]={rela,4,0x40,0,jump_rela,72u*jump_count,symtab,count,8,24};
            auto dst=(Elf64_Rela_Dev*)(out+jump_rela);
            unsigned j=0;
            for (unsigned i=0; i<td.func_count; ++i) {
                const FuncJob& job=jobs[td.func_start+i];
                for (unsigned id=job.jump_head; id; id=a64_jump_site(env,id).next) {
                    const A64JumpSite& site=a64_jump_site(env,id);
                    if (site.capability) continue;
                    uint64_t sec=env.syms[job.sym_id].section;
                    elf_write_rela_64(dst,3*j,16*j,(sec<<32)|261,job.text_sec_off+site.pc);
                    elf_write_rela_64(dst,3*j+1,16*j+4,(sec<<32)|261,job.text_sec_off+site.target);
                    // TU symbol ID is translated once the parallel map is ready.
                    elf_write_rela_64(dst,3*j+2,16*j+8,((uint64_t)site.key<<32)|260,site.addend);
                    ++j;
                }
            }
        }
        count+=2;
        pos=jump_rela+72*jump_count;
    }

    // Use section symbols for both signed, self-relative pointers.
    // A BUG record contains two 32-bit displacements, line and flags.
    __device__ void bug_table(const TuEnv& env, const TuDesc& td, const FuncJob* jobs, unsigned symtab) {
        unsigned n = 0;
        for (unsigned i=0; i<td.func_count; ++i)
            for (unsigned id=jobs[td.func_start+i].bug_head; id; id=a64_bug_site(env,id).next) ++n;
        if (!n) return;
        unsigned table = name("__bug_table"), rela = name(".rela__bug_table");
        pos = (pos+3u) & ~3u;
        unsigned relpos = (pos+12*n+7u) & ~7u;
        if (out) {
            headers[count] = {table,1,3,0,pos,12u*n,0,0,4,0};
            headers[count+1] = {rela,4,0x40,0,relpos,48u*n,symtab,count,8,24};
            auto dst = (Elf64_Rela_Dev*)(out+relpos);
            unsigned j = 0;
            for (unsigned i=0; i<td.func_count; ++i) {
                const FuncJob& job = jobs[td.func_start+i];
                for (unsigned id=job.bug_head; id; id=a64_bug_site(env,id).next) {
                    const A64BugSite& site = a64_bug_site(env,id);
                    unsigned sec = env.syms[job.sym_id].section;
                    unsigned off = 12*j;
                    *(uint32_t*)(out+pos+off+8) = site.line_flags;
                    elf_write_rela_64(dst,2*j,off,((uint64_t)sec<<32)|261,job.text_sec_off+site.pc);
                    elf_write_rela_64(dst,2*j+1,off+4,((uint64_t)ELF_SEC_RODATA<<32)|261,site.file);
                    ++j;
                }
            }
        }
        count += 2;
        pos = relpos + 48*n;
    }
    // DWARF CFI with a four-byte code alignment factor. Frame pointers
    // keep CFA stable across dynamic allocation and outgoing calls.
    __device__ void unwind(const TuEnv& env, const TuDesc& td, const FuncJob* jobs, unsigned symtab) {
        unsigned n = 0;
        for (unsigned i=0; i<td.func_count; ++i)
            if (!(jobs[td.func_start+i].func_flags & (16u|64u))) ++n;
        if (!n) return;
        unsigned eh = name(".eh_frame"), rela = name(".rela.eh_frame");
        pos = (pos+7u) & ~7u;
        unsigned start = pos;
        auto byte = [&](unsigned v) { if (out) out[pos] = v; ++pos; };
        auto word = [&](unsigned v) { for (int i=0; i<4; ++i) byte(v >> (8*i)); };
        auto uleb = [&](unsigned v) {
            do { byte((v & 127) | (v >= 128 ? 128 : 0)); v >>= 7; } while (v);
        };
        // CIE v1, zR augmentation, data alignment -8, LR=x30,
        // DW_EH_PE_pcrel | DW_EH_PE_sdata4, initial CFA=SP.
        bool gnu = env.compile_flags & CF_A64_GNU;
        word(gnu ? 16 : 20); word(0);
        byte(1); byte('z'); byte('R'); byte(0);
        byte(4); byte(0x78); byte(30); byte(1); byte(0x1b);
        byte(0x0c); byte(31); byte(0); if (!gnu) word(0);
        unsigned remaining = n;
        unsigned prefix = env.compile_flags & CF_A64_PATCH_4_2 ? 2 : 0;
        for (unsigned i=0; i<td.func_count; ++i) {
            const FuncJob& job = jobs[td.func_start+i];
            if (job.func_flags & (16u|64u)) continue;
            unsigned fde = pos;
            word(0); word(fde+4-start); word(0); word(job.code_len-4*prefix);
            byte(0); // empty FDE augmentation
            unsigned pc = prefix;
            auto advance = [&](unsigned next) {
                unsigned delta = next - pc;
                if (delta && delta < 64) byte(0x40 | delta);
                else if (delta) { byte(4); word(delta); }
                pc = next;
            };
            const A64FrameInfo& frame = job.frame;
            --remaining;
            if (frame.frameless) {
                while (pos & (gnu && remaining ? 3 : 7)) byte(0);
                if (out) *(uint32_t*)(out+fde) = pos-fde-4;
                continue;
            }
            unsigned first = 2*prefix;
            if (frame.pac) { advance(++first); byte(0x2d); } // negate_ra_state
            advance(first+1); // stp x29,x30,[sp,#-16]!
            byte(0x0e); byte(16);
            byte(0x9d); byte(2); byte(0x9e); byte(1);
            advance(first+3); // mov x29,x15
            byte(0x0d); byte(29);
            int offset = frame.save_base;
            for (int k=0; k<5; ++k) if (frame.save_pc[k]) {
                advance(frame.save_pc[k]);
                byte(0x80+19+k); uleb((16-offset)/8);
                offset -= 8;
            }
            advance(frame.leave_pc);
            for (int k=0; k<5; ++k) if (frame.save_pc[k]) byte(0xc0+19+k);
            advance(frame.leave_pc+2); // ldp x29,x30,[sp],#16
            byte(0x0c); byte(31); byte(0); byte(0xdd); byte(0xde);
            if (frame.pac) { advance(frame.leave_pc+4); byte(0x2d); }
            while (pos & 7) byte(0);
            if (out) *(uint32_t*)(out+fde) = pos-fde-4;
        }
        if (out) {
            headers[count] = {eh,1,2,0,start,pos-start,0,0,8,0};
            headers[count+1] = {rela,4,0x40,0,pos,24u*n,symtab,count,8,24};
            auto dst = (Elf64_Rela_Dev*)(out+pos);
            unsigned fde = gnu ? 20 : 24, j = 0;
            for (unsigned i=0; i<td.func_count; ++i) {
                const FuncJob& job = jobs[td.func_start+i];
                if (job.func_flags & (16u|64u)) continue;
                unsigned sec = env.syms[job.sym_id].section;
                elf_write_rela_64(dst,j++,fde+8,((uint64_t)sec<<32)|261,job.text_sec_off+4*prefix);
                fde += 4 + *(uint32_t*)(out+start+fde);
            }
        }
        count += 2;
        pos += 24*n;
    }

    __device__ void add(const TuEnv& env, const TuDesc& td, const FuncJob* jobs,
                        unsigned nc, unsigned symtab, A64DebugInput debug) {
        if (env.compile_flags & CF_A64_DWARF4) {
            A64Dwarf dwarf{out,pos};
            dwarf.write(*this,env,td,jobs,symtab,debug);
        }
        if (env.compile_flags & CF_A64_PAC_RET) {
            unsigned note = name(".note.gnu.property");
            pos = (pos+7u) & ~7u;
            if (out) {
                const uint32_t property[] = {4,16,5,0x00554e47,0xc0000000,4,2,0};
                for (unsigned i=0; i<8; ++i) ((uint32_t*)(out+pos))[i] = property[i];
                headers[count] = {note,7,2,0,pos,32,0,0,8,0};
            }
            ++count;
            pos += 32;
            unsigned attrs = name(".ARM.attributes");
            if (out) {
                // AEABI feature bits, optional ULEB128: BTI=0, PAC=1, GCS=0.
                const char data[] = "A\x23\0\0\0" "aeabi_feature_and_bits\0\1\0\0\0\1\1\2";
                static_assert(sizeof(data) == 36);
                for (unsigned i=0; i<sizeof(data); ++i) out[pos+i] = data[i];
                headers[count] = {attrs,0x70000003,0,0,pos,sizeof(data),0,0,1,0};
            }
            ++count;
            pos += 36;
        }
        if (env.asm_text_used) {
            bug_table(env,td,jobs,symtab);
            jump_table(env,td,jobs,symtab);
        }
        if (env.compile_flags & CF_A64_UNWIND) unwind(env,td,jobs,symtab);
        if (!(env.compile_flags & CF_A64_PATCH_4_2)) return;
        for (unsigned sec=1; sec<5+nc; ++sec) {
            if (sec != ELF_SEC_TEXT && (sec < 5 || !env.custom_secs[sec-5].is_exec)) continue;
            unsigned n = 0;
            for (unsigned i=0; i<td.func_count; ++i) {
                const FuncJob& job = jobs[td.func_start+i];
                if (!(job.func_flags & (16u|64u)) && env.syms[job.sym_id].section == sec) ++n;
            }
            if (!n) continue;
            unsigned table = name("__patchable_function_entries");
            unsigned rela = name(".rela__patchable_function_entries");
            pos = (pos+7u) & ~7u;
            if (out) {
                headers[count] = {table,1,0x83,0,pos,8u*n,sec,0,8,0};
                headers[count+1] = {rela,4,0x40,0,pos+8u*n,24u*n,symtab,count,8,24};
                auto dst = (Elf64_Rela_Dev*)(out+pos+8u*n);
                unsigned j = 0;
                for (unsigned i=0; i<td.func_count; ++i) {
                    const FuncJob& job = jobs[td.func_start+i];
                    if (job.func_flags & (16u|64u) || env.syms[job.sym_id].section != sec) continue;
                    elf_write_rela_64(dst,j,8u*j,((uint64_t)sec<<32)|257,job.text_sec_off);
                    ++j;
                }
            }
            count += 2;
            pos += 32u*n;
        }
    }
};

// Stage 1: Block-Parallel Per-TU ELF64 Layout (<<<num_tus, 256>>>)
// ============================================================
static __global__ void k_elf_layout_tus(
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    uint32_t num_jobs,
    const char* __restrict__ d_src,
    ElfOutputDesc* __restrict__ d_out,
    uint32_t* __restrict__ d_tu_elf_sizes, A64DebugInput debug = {})
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;

    const TuDesc& td = d_tus[tu];
    TuEnv& env = d_envs[tu];
    if (env.has_real_asm == 2u || env.expression_exhausted) {
        if (tid == 0u) {
            ElfOutputDesc desc{};
            desc.expression_exhausted = env.expression_exhausted;
            d_out[tu] = desc;
            d_tu_elf_sizes[tu] = 0;
        }
        return;
    }

    uint32_t nc = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs)
                  ? env.num_custom_secs : (env.custom_secs ? env.max_custom_secs : 0u);
    if (nc > MAX_CUSTOM_SECS_TU) nc = MAX_CUSTOM_SECS_TU;

    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_text_off;
    __shared__ uint32_t s_trelocs;
    __shared__ uint32_t s_drelocs;
    __shared__ uint32_t s_has_cust_exec;
    __shared__ uint32_t s_text_align;
    __shared__ uint8_t  s_fn_align64[256];
    __shared__ uint32_t s_any_alias;
    __shared__ uint32_t s_csec_size[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_csec_reloc[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_csec_align[MAX_CUSTOM_SECS_TU];
    __shared__ uint8_t  s_csec_exec[MAX_CUSTOM_SECS_TU];
    // Chunk scratch for rare custom-exec function chunks (3 KB SMEM total)
    __shared__ uint32_t s_fn_len[256];
    __shared__ uint32_t s_fn_rcnt[256];
    __shared__ uint32_t s_fn_off[256];
    __shared__ uint32_t s_fn_roff[256];
    __shared__ uint16_t  s_fn_sec[256]; // 0=skip, 1=std .text, >=5=custom sec

    if (tid == 0u) {
        s_text_off = 0u;
        s_trelocs = 0u;
        s_drelocs = 0u;
        s_has_cust_exec = 0u;
        s_text_align = function_alignment(env.compile_flags);
        s_any_alias = 0u;
    }
    for (uint32_t c = tid; c < nc; c += 256u) {
        s_csec_size[c]  = 0u;
        s_csec_reloc[c] = 0u;
        s_csec_align[c] = env.custom_secs[c].align;
        s_csec_exec[c]  = env.custom_secs[c].is_exec;
    }
    __syncthreads();

    // Data-only TUs skip the function reachability pass. Keep externs
    // referenced by initializers, without importing every header prototype.
    if ((env.compile_flags & CF_AARCH64) && !td.func_count) {
        unsigned ns = env.num_syms < env.max_syms ? env.num_syms : env.max_syms;
        for (unsigned i = tid; i < env.num_data_relocs; i += blockDim.x) {
            const RelocRec& r = env.data_relocs[i];
            if (r.target_kind == REL_SYM && r.target_id < ns)
                atomicOr((uint32_t*)&env.syms[r.target_id].is_referenced, 4u);
        }
        __syncthreads();
        for (unsigned i = tid; i < ns; i += blockDim.x) {
            SymRec& s = env.syms[i];
            if (!s.is_defined && !s.is_alias && !s.is_referenced && s.linkage == LINK_EXTERN)
                s.linkage = LINK_LOCAL;
        }
        __syncthreads();
    }
    const unsigned func_align = function_alignment(env.compile_flags);
    const unsigned prefix = (env.compile_flags & CF_A64_PATCH_4_2) ? 8u : 0u;
    // 1. Assign aligned code offsets and exact relocation offsets.
    uint32_t fc = td.func_count;
    uint32_t fs_base = td.func_start;
    for (uint32_t base = 0u; base < fc; base += 256u) {
        uint32_t j = base + tid;
        uint32_t sym_id = 0u;
        uint32_t clen = 0u;
        uint32_t rcnt = 0u;
        uint16_t  fsec = 0u; // 0=skip, 1=std .text, >=5=custom
        uint8_t   want_a64 = 0u;

        if (j < fc) {
            FuncJob& fj = d_jobs[fs_base + j];
            uint32_t ff = fj.func_flags;
            if (!(ff & 16u)) {
                sym_id = fj.sym_id;
                if (ff & 64u) {
                    // Hybrid GPU-ELF + Mini-GAS: Mini-GAS defines this FJ_HAS_ASM function!
                    env.syms[sym_id].is_defined = 0;
                    env.syms[sym_id].section = SEC_UNDEF;
                } else {
                    clen = fj.code_len;
                    rcnt = fj.reloc_count;
                    want_a64 = (ff & 4096u) ? 1u : 0u; // FJ_ALIGN64
                    uint16_t sec = env.syms[sym_id].section;
                    if (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < nc) {
                        fsec = sec;
                    } else {
                        fsec = SEC_TEXT;
                    }
                }
            }
        }

        int any_cust = __syncthreads_or(fsec >= SEC_FIRST_CUSTOM || want_a64);
        if (!any_cust) {
            // Fast 256-thread parallel path (100% of zlib/SQLite/FFmpeg & 95%+ of Linux chunks!)
            uint32_t cur_base     = (s_text_off + func_align-1) & ~(func_align-1);
            uint32_t trelocs_base = s_trelocs;
            uint32_t alen  = (fsec == SEC_TEXT) ? ((clen + func_align-1) & ~(func_align-1)) : 0u;
            uint32_t rc_in = (fsec == SEC_TEXT) ? rcnt : 0u;
            uint32_t tot_a = 0u, tot_r = 0u;
            uint32_t ex_a = elf_block_exc_sum_256(alen, s_warp, tot_a);
            __syncthreads();
            uint32_t ex_r = elf_block_exc_sum_256(rc_in, s_warp, tot_r);
            __syncthreads();

            uint32_t my_end = 0u;
            if (fsec == SEC_TEXT) {
                uint32_t my_off = cur_base + ex_a;
                my_end = my_off + clen;
                FuncJob& fj = d_jobs[fs_base + j];
                fj.text_sec_off = my_off;
                fj.error_code   = (int32_t)(trelocs_base + ex_r); // exact .rela.text start slot!
                SymRec& fs = env.syms[sym_id];
                fs.val        = (int64_t)my_off + prefix;
                if (env.compile_flags & CF_AARCH64) fs.elf_size = clen - prefix;
                fs.section    = SEC_TEXT;
                fs.is_defined = 1;
            }
            // Exact text_off = max_{active}(my_off + clen) (handles code_len==0 bit-identically!)
            uint32_t wmax = elf_warp_reduce_max(my_end);
            if ((tid & 31u) == 0u && wmax > 0u) atomicMax(&s_text_off, wmax);
            if (tid == 0u) s_trelocs = trelocs_base + tot_r;
            __syncthreads();
        } else {
            // Rare custom-exec or .balign 64 chunk: SMEM-resident sequential scan (exact alignments, ~0.5us!)
            s_fn_sec[tid]     = fsec;
            s_fn_len[tid]     = clen;
            s_fn_rcnt[tid]    = rcnt;
            s_fn_align64[tid] = want_a64;
            __syncthreads();
            if (tid == 0u) {
                uint32_t chunk_n = (fc - base < 256u) ? (fc - base) : 256u;
                uint32_t toff = s_text_off;
                uint32_t trel = s_trelocs;
                for (uint32_t k = 0u; k < chunk_n; k++) {
                    uint16_t sc = s_fn_sec[k];
                    if (sc == 0u) continue;
                    uint32_t fa = (s_fn_align64[k] && func_align < 64u) ? 64u : func_align;
                    if (sc >= SEC_FIRST_CUSTOM) {
                        uint32_t cidx = (uint32_t)(sc - SEC_FIRST_CUSTOM);
                        uint32_t al = (s_csec_align[cidx] >= fa) ? s_csec_align[cidx] : fa;
                        uint32_t sz = (s_csec_size[cidx] + al - 1u) & ~(al - 1u);
                        s_fn_off[k]  = sz;
                        s_fn_roff[k] = s_csec_reloc[cidx];
                        s_csec_size[cidx]  = sz + s_fn_len[k];
                        s_csec_reloc[cidx] += s_fn_rcnt[k];
                        s_csec_exec[cidx]  = 1;
                        s_csec_align[cidx] = al;
                        s_has_cust_exec = 1u;
                    } else {
                        if (fa > s_text_align) s_text_align = fa;
                        toff = (toff + fa - 1u) & ~(fa - 1u);
                        s_fn_off[k]  = toff;
                        s_fn_roff[k] = trel;
                        toff += s_fn_len[k];
                        trel += s_fn_rcnt[k];
                    }
                }
                s_text_off = toff;
                s_trelocs  = trel;
            }
            __syncthreads();
            if (fsec != 0u) {
                uint32_t my_off = s_fn_off[tid];
                FuncJob& fj = d_jobs[fs_base + j];
                fj.text_sec_off = my_off;
                fj.error_code   = (int32_t)s_fn_roff[tid];
                SymRec& fs = env.syms[sym_id];
                fs.val        = (int64_t)my_off + prefix;
                if (env.compile_flags & CF_AARCH64) fs.elf_size = clen - prefix;
                fs.section    = fsec;
                fs.is_defined = 1;
            }
            __syncthreads();
        }
    }

    // 2. Pack custom data/bss section items sequentially with alignment (ncd <= MAX_CDATA_ITEMS_TU)
    uint32_t ncd = (env.cdata_items && env.num_cdata_items <= env.max_cdata_items)
                   ? env.num_cdata_items : (env.cdata_items ? env.max_cdata_items : 0u);
    if (ncd > 0u && tid == 0u) {
        for (uint32_t i = 0u; i < ncd; i++) {
            CustomDataItem& it = env.cdata_items[i];
            if (it.sec_idx >= nc) continue;
            uint32_t cidx = it.sec_idx;
            uint32_t al = it.align ? it.align : 1u;
            if (al > s_csec_align[cidx]) s_csec_align[cidx] = al;
            uint32_t sz = (s_csec_size[cidx] + al - 1u) & ~(al - 1u);
            it.sec_off = sz;
            if (it.sym_id < env.num_syms) {
                env.syms[it.sym_id].val = (int64_t)sz;
            }
            s_csec_size[cidx] = sz + it.size;
        }
    }
    __syncthreads();

    // 3. Count .rela.data vs custom section data relocs & map custom data reloc offsets!
    uint32_t ndr = env.num_data_relocs;
    if (nc == 0u) {
        if (tid == 0u) s_drelocs = ndr;
    } else if (ndr > 0u) {
        uint32_t my_dr = 0u;
        for (uint32_t r = tid; r < ndr; r += 256u) {
            RelocRec& rr = env.data_relocs[r];
            if (rr.src_sec >= SEC_FIRST_CUSTOM && (uint32_t)(rr.src_sec - SEC_FIRST_CUSTOM) < nc) {
                uint16_t cidx = rr.src_sec - SEC_FIRST_CUSTOM;
                atomicAdd(&s_csec_reloc[cidx], 1u);
                for (uint32_t i = 0u; i < ncd; i++) {
                    const CustomDataItem& it = env.cdata_items[i];
                    if (it.sec_idx == cidx && it.data_off != UINT32_MAX &&
                        rr.offset >= it.data_off && rr.offset < it.data_off + it.size) {
                        rr.offset = it.sec_off + (rr.offset - it.data_off);
                        break;
                    }
                }
            } else {
                my_dr++;
            }
        }
        uint32_t wdr = elf_warp_reduce_sum(my_dr);
        if ((tid & 31u) == 0u && wdr > 0u) atomicAdd(&s_drelocs, wdr);
    }
    __syncthreads();

    // Write back updated custom section descriptors
    for (uint32_t c = tid; c < nc; c += 256u) {
        env.custom_secs[c].size      = s_csec_size[c];
        env.custom_secs[c].reloc_cnt = s_csec_reloc[c];
        env.custom_secs[c].align     = s_csec_align[c];
        env.custom_secs[c].is_exec   = s_csec_exec[c];
    }

    // 4 & 5 FUSED: Parallel alias resolution + ELF symbol & strtab counting in ONE pass!
    uint32_t nsyms = env.num_syms;
    uint32_t my_loc = 0u, my_glb = 0u, my_str = 0u;
    uint32_t my_alias = 0u;
    for (uint32_t i = tid; i < nsyms; i += 256u) {
        SymRec& s = env.syms[i];
        uint8_t is_al = __ldg(&s.is_alias);
        if (is_al && s.alias_len > 0u) {
            my_alias = 1u;
            const char* anm = tu_str_ptr(env, d_src, s.alias_off);
            uint64_t ah = fnv1a_hash(anm, s.alias_len);
            int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, ah, anm, s.alias_len);
            if (tsid < 0) {
                for (uint32_t k = 0u; k < nsyms; k++) {
                    if (env.syms[k].asm_name_len == s.alias_len) {
                        const char* knm = tu_str_ptr(env, d_src, env.syms[k].asm_name_off);
                        if (dev_streq(knm, env.syms[k].asm_name_len, anm, s.alias_len)) {
                            tsid = (int32_t)k; break;
                        }
                    }
                }
            }
            if (tsid >= 0 && env.syms[tsid].is_defined) {
                s.section    = env.syms[tsid].section;
                s.val        = env.syms[tsid].val;
                s.is_defined = 1;
            } else {
                s.is_defined = 0;
                s.section    = SEC_UNDEF;
            }
        }
        uint8_t kind = __ldg(&s.kind);
        uint8_t link = __ldg(&s.linkage);
        if ((kind != SYM_VAR && kind != SYM_FUNC) || link == LINK_LOCAL) continue;
        if (link == LINK_STATIC) my_loc++; else my_glb++;
        uint32_t alen = __ldg(&s.asm_name_len);
        uint32_t nlen = (alen > 0u) ? alen : __ldg(&s.name_len);
        my_str += nlen + 1u;
    }

    if (my_alias) atomicOr(&s_any_alias, 1u);
    uint32_t w_loc = elf_warp_reduce_sum(my_loc);
    uint32_t w_glb = elf_warp_reduce_sum(my_glb);
    uint32_t w_str = elf_warp_reduce_sum(my_str);

    __shared__ uint32_t s_tot_loc, s_tot_glb, s_tot_str;
    if (tid == 0u) { s_tot_loc = 0u; s_tot_glb = 0u; s_tot_str = 0u; }
    __syncthreads();
    if ((tid & 31u) == 0u) {
        if (w_loc) atomicAdd(&s_tot_loc, w_loc);
        if (w_glb) atomicAdd(&s_tot_glb, w_glb);
        if (w_str) atomicAdd(&s_tot_str, w_str);
    }
    __syncthreads();

    // Rare 2nd pass for chained aliases (A -> B -> target) ONLY if any alias existed
    if (s_any_alias) {
        for (uint32_t i = tid; i < nsyms; i += 256u) {
            SymRec& s = env.syms[i];
            if (!s.is_alias || s.alias_len == 0u || s.is_defined) continue;
            const char* anm = tu_str_ptr(env, d_src, s.alias_off);
            uint64_t ah = fnv1a_hash(anm, s.alias_len);
            int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, ah, anm, s.alias_len);
            if (tsid >= 0 && env.syms[tsid].is_defined) {
                s.section    = env.syms[tsid].section;
                s.val        = env.syms[tsid].val;
                s.is_defined = 1;
            }
        }
    }

    // 6. Compute shstrtab size and total ELF64 size (thread 0)
    if (tid == 0u) {
        uint32_t text_off   = s_text_off;
        uint32_t trelocs    = s_trelocs;
        uint32_t drelocs    = s_drelocs;
        uint32_t n_local    = 5u + nc + s_tot_loc + ((env.compile_flags & CF_A64_DWARF4) ? 2u : 0u);
        uint32_t n_elf_syms = n_local + s_tot_glb;
        uint32_t strtab_sz  = 1u + s_tot_str;

        uint32_t shstr_sz = 90u;
        uint32_t n_crelas = 0u;
        for (uint32_t c = 0u; c < nc; c++) {
            shstr_sz += env.custom_secs[c].name_len + 1u;
            if (s_csec_reloc[c] > 0u) {
                n_crelas++;
                shstr_sz += 5u + env.custom_secs[c].name_len + 1u;
            }
        }
        uint32_t num_elf_secs = 11u + nc + n_crelas;

        auto align16 = [](uint32_t v) -> uint32_t { return (v + 15u) & ~15u; };
        uint32_t sz = sizeof(Elf64_Ehdr_Dev);
        sz = align16(sz) + text_off;
        sz = align16(sz) + env.rodata_size;
        sz = align16(sz) + env.data_size;
        for (uint32_t c = 0u; c < nc; c++) {
            if (!env.custom_secs[c].is_nobits) {
                uint32_t al = s_csec_align[c];
                if (al < 16u) al = 16u;
                if (al > 4096u) al = 4096u;
                sz = (sz + al - 1u) & ~(al - 1u);
                sz += s_csec_size[c];
            }
        }
        sz = align16(sz) + n_elf_syms * (uint32_t)sizeof(Elf64_Sym_Dev);
        sz = align16(sz) + strtab_sz;
        sz = align16(sz) + trelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        sz = align16(sz) + drelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        for (uint32_t c = 0u; c < nc; c++) {
            if (s_csec_reloc[c] > 0u) {
                sz = align16(sz) + s_csec_reloc[c] * (uint32_t)sizeof(Elf64_Rela_Dev);
            }
        }
        if (env.compile_flags & CF_AARCH64) {
            A64Sections extra{sz,shstr_sz,num_elf_secs,nullptr,nullptr,nullptr};
            extra.add(env,td,d_jobs,nc,5u+nc,debug);
            sz = extra.pos;
            shstr_sz = extra.names;
            num_elf_secs = extra.count;
        }
        sz = align16(sz) + shstr_sz;
        sz = align16(sz) + num_elf_secs * (uint32_t)sizeof(Elf64_Shdr_Dev);

        ElfOutputDesc desc{};
        desc.out_off          = 0u;
        desc.out_size         = sz;
        desc.text_size        = text_off;
        desc.text_reloc_count = trelocs;
        desc.data_reloc_count = drelocs;
        desc.sym_local_cnt    = n_local;
        desc.sym_total_cnt    = n_elf_syms;
        desc.strtab_size      = strtab_sz;
        desc.text_off         = 0u;
        desc.relat_off        = 0u;
        desc.has_cust_exec    = (s_has_cust_exec ? 1u : 0u) | (s_text_align >= 64u ? 2u : 0u);
        d_out[tu]             = desc;
        d_tu_elf_sizes[tu]    = sz;
    }
}

// ============================================================
// Stage 2A: 256-Thread Block-Parallel Headers + .symtab + .strtab + .rela.data + Data/Rodata
// (Caller zeroes d_elf_buf via 900 GB/s cudaMemsetAsync before launch!)
// ============================================================
static __global__ void k_elf_emit_tus(
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const uint8_t* __restrict__ d_code_arena,
    const RelocRec* __restrict__ d_reloc_arena,
    const char* __restrict__ d_src,
    ElfOutputDesc* __restrict__ d_out,
    const uint32_t* __restrict__ d_tu_elf_offs,
    uint8_t* __restrict__ d_elf_buf,
    uint32_t* __restrict__ d_sym_to_elf_all,
    uint32_t max_syms_per_tu,
    uint32_t emit_text_inline = 1u, A64DebugInput debug = {}, uint32_t* failed = nullptr)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;

    const TuDesc& td = d_tus[tu];
    const TuEnv& env = d_envs[tu];
    ElfOutputDesc eo = d_out[tu];
    uint32_t base_off = d_tu_elf_offs[tu];
    if (tid == 0u) d_out[tu].out_off = base_off;

    uint32_t total_sz = eo.out_size;
    if (total_sz == 0u) return;

    uint8_t* out = d_elf_buf + base_off;
    uint32_t* sym_map = d_sym_to_elf_all + (size_t)tu * max_syms_per_tu;

    uint32_t nc = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs)
                  ? env.num_custom_secs : (env.custom_secs ? env.max_custom_secs : 0u);
    if (nc > MAX_CUSTOM_SECS_TU) nc = MAX_CUSTOM_SECS_TU;

    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_text_off, s_rodata_off, s_data_off;
    __shared__ uint32_t s_csec_off[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_crela_off[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_csec_shname[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_crela_shname[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_crpos[MAX_CUSTOM_SECS_TU];
    __shared__ uint32_t s_symtab_off, s_strtab_off;
    __shared__ uint32_t s_jump_rela, s_jump_count, s_alt_off, s_alt_rela, s_alt_count;
    __shared__ uint32_t s_relat_off, s_relad_off, s_shstr_off, s_shdr_off;
    // Scratch for rare custom data reloc chunks
    __shared__ uint16_t  s_dr_cidx[256];
    __shared__ uint32_t s_dr_pos[256];

    auto align16 = [](uint32_t v) -> uint32_t { return (v + 15u) & ~15u; };

    // 1. Thread 0 computes exact section offsets and emits Ehdr, Shdr, shstrtab, and section syms
    if (tid == 0u) {
        uint32_t text_sz    = eo.text_size;
        uint32_t trelocs    = eo.text_reloc_count;
        uint32_t drelocs    = eo.data_reloc_count;
        uint32_t n_local    = eo.sym_local_cnt;
        uint32_t n_total    = eo.sym_total_cnt;
        uint32_t strtab_sz  = eo.strtab_size;
        uint32_t symtab_sz  = n_total * (uint32_t)sizeof(Elf64_Sym_Dev);

        uint32_t sec_symtab = 5u + nc;
        uint32_t sec_strtab = 6u + nc;
        uint32_t sec_relat  = 7u + nc;
        uint32_t sec_relad  = 8u + nc;
        uint32_t sec_shstr  = 9u + nc;
        uint32_t sec_gnustk = 10u + nc;

        uint32_t cur = sizeof(Elf64_Ehdr_Dev);
        s_text_off   = align16(cur); cur = s_text_off + text_sz;
        s_rodata_off = align16(cur); cur = s_rodata_off + env.rodata_size;
        s_data_off   = align16(cur); cur = s_data_off + env.data_size;
        for (uint32_t c = 0u; c < nc; c++) {
            if (!env.custom_secs[c].is_nobits) {
                uint32_t al = env.custom_secs[c].align;
                if (al < 16u) al = 16u;
                if (al > 4096u) al = 4096u;
                cur = (cur + al - 1u) & ~(al - 1u);
                s_csec_off[c] = cur;
                cur += env.custom_secs[c].size;
            } else {
                s_csec_off[c] = cur;
            }
            s_crpos[c] = 0u;
        }
        s_symtab_off = align16(cur); cur = s_symtab_off + symtab_sz;
        s_strtab_off = align16(cur); cur = s_strtab_off + strtab_sz;
        s_relat_off  = align16(cur); cur = s_relat_off  + trelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        s_relad_off  = align16(cur); cur = s_relad_off  + drelocs * (uint32_t)sizeof(Elf64_Rela_Dev);
        uint32_t n_crelas = 0u;
        for (uint32_t c = 0u; c < nc; c++) {
            if (env.custom_secs[c].reloc_cnt > 0u) {
                s_crela_off[c] = align16(cur);
                cur = s_crela_off[c] + env.custom_secs[c].reloc_cnt * (uint32_t)sizeof(Elf64_Rela_Dev);
                n_crelas++;
            } else {
                s_crela_off[c] = 0u;
            }
        }

        unsigned extra_start = cur;
        A64Sections extra{cur,0,11u+nc+n_crelas,nullptr,nullptr,nullptr};
        const bool add_extra = env.compile_flags & CF_AARCH64;
        if (add_extra) extra.add(env,td,d_jobs,nc,sec_symtab,debug);
        s_shstr_off = align16(extra.pos);
        const char base_shstr[] = "\0.text\0.rodata\0.data\0.bss\0.symtab\0.strtab\0.rela.text\0.rela.data\0.shstrtab\0.note.GNU-stack";
        uint32_t shstr_pos = (uint32_t)sizeof(base_shstr);
        for (uint32_t k = 0u; k < shstr_pos; k++) out[s_shstr_off + k] = (uint8_t)base_shstr[k];
        for (uint32_t c = 0u; c < nc; c++) {
            const CustomSecRec& cs = env.custom_secs[c];
            const char* cnm = tu_str_ptr(env, d_src, cs.name_off);
            s_csec_shname[c] = shstr_pos;
            for (uint32_t k = 0u; k < cs.name_len; k++) out[s_shstr_off + shstr_pos++] = (uint8_t)cnm[k];
            out[s_shstr_off + shstr_pos++] = 0;
            if (cs.reloc_cnt > 0u) {
                s_crela_shname[c] = shstr_pos;
                const char pfx[] = ".rela";
                for (int k = 0; k < 5; k++) out[s_shstr_off + shstr_pos++] = (uint8_t)pfx[k];
                for (uint32_t k = 0u; k < cs.name_len; k++) out[s_shstr_off + shstr_pos++] = (uint8_t)cnm[k];
                out[s_shstr_off + shstr_pos++] = 0;
            }
        }
        unsigned base_names = shstr_pos;
        shstr_pos += extra.names;
        cur = s_shstr_off + shstr_pos;
        s_shdr_off = align16(cur);

        // Save .text and .rela.text offsets for Stage 2B (k_elf_emit_funcs)
        d_out[tu].text_off  = s_text_off;
        d_out[tu].relat_off = s_relat_off;

        uint32_t num_elf_secs = extra.count;

        // Emit ELF64 Header
        Elf64_Ehdr_Dev* eh = (Elf64_Ehdr_Dev*)out;
        eh->e_ident[0] = 0x7F; eh->e_ident[1] = 'E'; eh->e_ident[2] = 'L'; eh->e_ident[3] = 'F';
        eh->e_ident[4] = 2; eh->e_ident[5] = 1; eh->e_ident[6] = 1;
        eh->e_type      = 1;  // ET_REL
        eh->e_machine   = (env.compile_flags & CF_AARCH64) ? 183 : 62;
        eh->e_version   = 1;
        eh->e_shoff     = s_shdr_off;
        eh->e_ehsize    = sizeof(Elf64_Ehdr_Dev);
        eh->e_shentsize = sizeof(Elf64_Shdr_Dev);
        eh->e_shnum     = (uint16_t)num_elf_secs;
        eh->e_shstrndx  = (uint16_t)sec_shstr;

        // Emit Section Headers
        Elf64_Shdr_Dev* sh = (Elf64_Shdr_Dev*)(out + s_shdr_off);
        s_jump_count=s_alt_count=0;
        if (add_extra) {
            A64Sections writer{extra_start,base_names,11u+nc+n_crelas,out,(char*)out+s_shstr_off,sh};
            writer.add(env,td,d_jobs,nc,sec_symtab,debug);
            if (writer.rt_overflow && failed) atomicMin(failed,tu);
            s_jump_rela=writer.jump_rela;
            s_jump_count=writer.jump_count;
            s_alt_off=writer.alt_off;
            s_alt_rela=writer.alt_rela;
            s_alt_count=writer.alt_count;
        }
        uint64_t text_align = (eo.has_cust_exec & 2u) ? 64ULL : (uint64_t)function_alignment(env.compile_flags);
        sh[1] = {1,  1, 6, 0, s_text_off, text_sz, 0, 0, text_align, 0};
        sh[2] = {7,  1, 2, 0, s_rodata_off, env.rodata_size, 0, 0, 16, 0};
        sh[3] = {15, 1, 3, 0, s_data_off,   env.data_size,   0, 0, 16, 0};
        sh[4] = {21, 8, 3, 0, s_data_off + env.data_size, env.bss_size, 0, 0, 16, 0};
        for (uint32_t c = 0u; c < nc; c++) {
            const CustomSecRec& cs = env.custom_secs[c];
            uint32_t shtype  = cs.is_nobits ? 8u : 1u;
            uint64_t shflags = cs.is_exec ? 6ULL : (cs.is_write ? 3ULL : 2ULL);
            if (cs.is_tls) shflags |= 0x400; // SHF_TLS
            if (cs.merge_strings) shflags |= 0x30; // SHF_MERGE | SHF_STRINGS
            uint64_t shalign = cs.align ? (uint64_t)cs.align : 1ULL;
            sh[5u + c] = {s_csec_shname[c], shtype, shflags, 0, s_csec_off[c], cs.size, 0, 0, shalign, cs.merge_strings ? 1u : 0u};
        }
        sh[sec_symtab] = {26, 2, 0,    0, s_symtab_off, symtab_sz, sec_strtab, n_local, 8, sizeof(Elf64_Sym_Dev)};
        sh[sec_strtab] = {34, 3, 0,    0, s_strtab_off, strtab_sz, 0, 0, 1, 0};
        sh[sec_relat]  = {42, 4, 0x40, 0, s_relat_off,  trelocs * (uint32_t)sizeof(Elf64_Rela_Dev), sec_symtab, ELF_SEC_TEXT, 8, sizeof(Elf64_Rela_Dev)};
        sh[sec_relad]  = {53, 4, 0x40, 0, s_relad_off,  drelocs * (uint32_t)sizeof(Elf64_Rela_Dev), sec_symtab, ELF_SEC_DATA, 8, sizeof(Elf64_Rela_Dev)};
        sh[sec_shstr]  = {64, 3, 0,    0, s_shstr_off,  shstr_pos, 0, 0, 1, 0};
        sh[sec_gnustk] = {74, 1, 0,    0, s_shdr_off,   0,         0, 0, 1, 0};

        uint32_t rsec_idx = 11u + nc;
        for (uint32_t c = 0u; c < nc; c++) {
            if (env.custom_secs[c].reloc_cnt > 0u) {
                sh[rsec_idx++] = {s_crela_shname[c], 4, 0x40, 0, s_crela_off[c],
                                  env.custom_secs[c].reloc_cnt * (uint32_t)sizeof(Elf64_Rela_Dev),
                                  sec_symtab, 5u + c, 8, sizeof(Elf64_Rela_Dev)};
            }
        }

        // Section symbols 1 .. 4+nc (STT_SECTION = 3, STB_LOCAL = 0)
        Elf64_Sym_Dev* esyms = (Elf64_Sym_Dev*)(out + s_symtab_off);
        if (env.compile_flags & CF_A64_DWARF4) {
            unsigned first = 11u+nc+n_crelas;
            elf_write_sym_64(esyms, sec_symtab, 0, 3, 0, first, 0, 0);
            elf_write_sym_64(esyms, sec_symtab+1, 0, 3, 0, first+1, 0, 0);
        }
        for (uint16_t sec = 1; sec < (uint16_t)(5u + nc); sec++) {
            elf_write_sym_64(esyms, sec, 0u, 3u, 0u, sec, 0ULL, 0ULL);
        }
    }
    __syncthreads();

    // Initialize instruction alignment gaps with architectural NOPs.
    // Both code-copy paths execute after the symbol pass barrier below.
    if (env.compile_flags & CF_AARCH64) {
        for (unsigned i=tid; i<eo.text_size/4; i+=blockDim.x)
            ((uint32_t*)(out+s_text_off))[i] = 0xd503201f;
    }

    // 2. 256-Thread Parallel .symtab + .strtab + sym_map Construction (100% BIT-EXACT!)
    Elf64_Sym_Dev* esyms = (Elf64_Sym_Dev*)(out + s_symtab_off);
    char* strtab = (char*)(out + s_strtab_off);
    uint32_t nsyms = env.num_syms;
    uint32_t loc_cur = 5u + nc + ((env.compile_flags & CF_A64_DWARF4) ? 2u : 0u);
    uint32_t glb_cur = eo.sym_local_cnt;
    uint32_t str_cur = 1u;

    for (uint32_t base = 0u; base < nsyms; base += 256u) {
        uint32_t i = base + tid;
        bool keep = false;
        bool is_local = false;
        uint32_t nlen = 0u;
        uint32_t name_off_sel = 0u;
        uint8_t kind = 0u;
        if (i < nsyms) {
            const SymRec& s = env.syms[i];
            kind = __ldg(&s.kind);
            uint8_t link = __ldg(&s.linkage);
            if ((kind == SYM_VAR || kind == SYM_FUNC) && link != LINK_LOCAL) {
                keep = true;
                is_local = (link == LINK_STATIC);
                uint32_t alen = __ldg(&s.asm_name_len);
                if (alen > 0u) {
                    name_off_sel = __ldg(&s.asm_name_off);
                    nlen = alen;
                } else {
                    name_off_sel = __ldg(&s.name_off);
                    nlen = __ldg(&s.name_len);
                }
            }
        }

        uint32_t packed_in = keep ? (is_local ? (1u << 16) : 1u) : 0u;
        uint32_t slen_in   = keep ? (nlen + 1u) : 0u;
        uint32_t packed_tot = 0u, str_tot = 0u;
        uint32_t packed_ex = elf_block_exc_sum_256(packed_in, s_warp, packed_tot);
        __syncthreads();
        uint32_t str_ex = elf_block_exc_sum_256(slen_in, s_warp, str_tot);
        __syncthreads();

        if (i < nsyms) {
            if (!keep) {
                sym_map[i] = 0u;
            } else {
                const SymRec& s = env.syms[i];
                uint32_t eidx = is_local
                    ? (loc_cur + (packed_ex >> 16))
                    : (glb_cur + (packed_ex & 0xFFFFu));
                uint32_t name_idx = str_cur + str_ex;
                sym_map[i] = eidx;

                // Copy symbol name into .strtab in parallel across all 256 threads!
                const char* nm = tu_str_ptr(env, d_src, name_off_sel);
                char* dst_s = strtab + name_idx;
                for (uint32_t k = 0u; k < nlen; k++) dst_s[k] = __ldg(nm + k);
                dst_s[nlen] = '\0';

                uint8_t is_def  = s.is_defined;
                uint8_t is_weak = __ldg(&s.is_weak);
                uint16_t sec     = __ldg(&s.section);
                uint8_t bind = is_local ? 0u : (is_weak ? 2u : 1u);
                uint8_t stt  = is_def ? ((kind == SYM_FUNC) ? 2u : 1u) : 0u;
                uint16_t shndx = ELF_SHN_UNDEF;
                if (is_def) {
                    if (sec >= 1u && sec <= 4u) shndx = sec;
                    else if (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < nc) shndx = sec;
                }
                uint64_t st_val = is_def ? (uint64_t)s.val : 0ULL;
                uint64_t st_sz  = (is_def && kind == SYM_VAR && s.type_id < env.num_types)
                                  ? (uint64_t)__ldg(&env.types[s.type_id].size) : 0ULL;

                uint8_t visibility = is_def && !is_local && (env.compile_flags & CF_VIS_HIDDEN) ? 2u : 0u;
                if (env.compile_flags & CF_AARCH64) {
                    if (!is_local && s.elf_visibility) visibility = s.elf_visibility - 1;
                    if (s.is_tls) stt = 6; // STT_TLS, including imported symbols
                    if (is_def && s.elf_size) st_sz = s.elf_size;
                    if (shndx >= SEC_FIRST_CUSTOM && env.custom_secs[shndx-SEC_FIRST_CUSTOM].asm_data) {
                        stt = 0; // A plain assembler label has no C object type or size.
                        st_sz = 0;
                    }
                }
                elf_write_sym_64(esyms, eidx, name_idx, (uint8_t)((bind << 4) | stt),
                                 visibility, shndx, st_val, st_sz);
            }
        }
        loc_cur += (packed_tot >> 16);
        glb_cur += (packed_tot & 0xFFFFu);
        str_cur += str_tot;
    }
    __syncthreads();

    for (unsigned j=tid; j<s_alt_count; j+=blockDim.x) {
        if (!(((uint32_t*)(out+s_alt_off))[3*j+2] & 0x8000u)) continue;
        auto& callback=((Elf64_Rela_Dev*)(out+s_alt_rela))[2*j+1];
        unsigned id=callback.r_info>>32;
        unsigned sym=id<min(env.num_syms,max_syms_per_tu) ? sym_map[id] : 0;
        if (!sym && failed) atomicMin(failed,tu);
        callback.r_info=((uint64_t)sym<<32)|261;
    }
    for (unsigned j=tid; j<s_jump_count; j+=blockDim.x) {
        auto& key=((Elf64_Rela_Dev*)(out+s_jump_rela))[3*j+2];
        unsigned id=key.r_info>>32;
        unsigned sym=id<min(env.num_syms,max_syms_per_tu) ? sym_map[id] : 0;
        if (!sym && failed) atomicMin(failed,tu);
        key.r_info=((uint64_t)sym<<32)|260;
    }

    // 3. Emit custom-exec functions (or ALL functions when emit_text_inline == 1 for Arch A/B!)
    if ((eo.has_cust_exec & 1u) || emit_text_inline) {
        uint32_t fc = td.func_count;
        uint32_t fs_base = td.func_start;
        for (uint32_t j = 0u; j < fc; j++) {
            const FuncJob& fj = d_jobs[fs_base + j];
            if (fj.func_flags & (16u | 64u)) continue;
            uint16_t fsec = env.syms[fj.sym_id].section;
            bool is_cust = (fsec >= SEC_FIRST_CUSTOM && (uint32_t)(fsec - SEC_FIRST_CUSTOM) < nc);
            if (!emit_text_inline && !is_cust) continue;

            uint32_t base_sec_off = is_cust ? s_csec_off[fsec - SEC_FIRST_CUSTOM] : s_text_off;
            elf_copy_block(out + base_sec_off + fj.text_sec_off, d_code_arena + fj.code_off, fj.code_len);

            uint32_t rcnt = fj.reloc_count;
            if (rcnt > 0u) {
                uint32_t rbase_off = is_cust ? s_crela_off[fsec - SEC_FIRST_CUSTOM] : s_relat_off;
                uint32_t rsec_off = (uint32_t)fj.error_code;
                Elf64_Rela_Dev* rdst = (Elf64_Rela_Dev*)(out + rbase_off) + rsec_off;
                for (uint32_t k = tid; k < rcnt; k += 256u) {
                    const RelocRec rr = d_reloc_arena[fj.reloc_off + k];
                    uint32_t esym = 0u; int64_t add = 0;
                    elf_resolve_reloc(rr, sym_map, esym, add, min(env.num_syms,max_syms_per_tu), failed, tu);
                    elf_write_rela_64(rdst, k, (uint64_t)(fj.text_sec_off + rr.offset),
                                      ((uint64_t)esym << 32) | elf_reloc_type(rr, env.compile_flags), add);
                }
                if (is_cust && tid == 0u) {
                    uint32_t cidx = fsec - SEC_FIRST_CUSTOM;
                    uint32_t end_p = rsec_off + rcnt;
                    if (end_p > s_crpos[cidx]) s_crpos[cidx] = end_p;
                }
            }
        }
        __syncthreads();
    }

    // 4. 256-Thread Parallel .rela.data & Custom Data Section Relocations
    uint32_t ndr = env.num_data_relocs;
    Elf64_Rela_Dev* rdata = (Elf64_Rela_Dev*)(out + s_relad_off);
    if (nc == 0u) {
        // Direct O(1) index parallel path (100% of zlib/SQLite/FFmpeg!)
        for (uint32_t k = tid; k < ndr; k += 256u) {
            const RelocRec rr = env.data_relocs[k];
            uint32_t esym = 0u; int64_t add = 0;
            elf_resolve_reloc(rr, sym_map, esym, add, min(env.num_syms,max_syms_per_tu), failed, tu);
            elf_write_rela_64(rdata, k, (uint64_t)rr.offset,
                              ((uint64_t)esym << 32) | elf_reloc_type(rr, env.compile_flags), add);
        }
    } else if (ndr > 0u) {
        uint32_t rdpos = 0u;
        for (uint32_t base = 0u; base < ndr; base += 256u) {
            uint32_t k = base + tid;
            uint16_t cidx = 0xFFFFu;
            bool is_std = false;
            RelocRec rr{};
            if (k < ndr) {
                rr = env.data_relocs[k];
                if (rr.src_sec >= SEC_FIRST_CUSTOM && (uint32_t)(rr.src_sec - SEC_FIRST_CUSTOM) < nc) {
                    cidx = rr.src_sec - SEC_FIRST_CUSTOM;
                } else {
                    is_std = true;
                }
            }
            int any_cust = __syncthreads_or(cidx != 0xFFFFu);
            uint32_t std_tot = 0u;
            uint32_t std_ex = elf_block_exc_sum_256(is_std ? 1u : 0u, s_warp, std_tot);
            __syncthreads();
            if (any_cust) {
                s_dr_cidx[tid] = cidx;
                __syncthreads();
                if (tid == 0u) {
                    uint32_t cn = (ndr - base < 256u) ? (ndr - base) : 256u;
                    for (uint32_t m = 0u; m < cn; m++) {
                        uint16_t ci = s_dr_cidx[m];
                        if (ci != 0xFFFFu) s_dr_pos[m] = s_crpos[ci]++;
                    }
                }
                __syncthreads();
            }
            if (k < ndr) {
                uint32_t esym = 0u; int64_t add = 0;
                elf_resolve_reloc(rr, sym_map, esym, add, min(env.num_syms,max_syms_per_tu), failed, tu);
                // Local assembler labels in mergeable string sections use
                // section-relative addends. Packing has fixed their offsets.
                if (!is_std && (env.compile_flags & CF_AARCH64) &&
                    env.custom_secs[cidx].asm_data && rr.target_kind == REL_SYM &&
                    rr.type == R_X86_64_PC32 && rr.target_id < min(env.num_syms,max_syms_per_tu)) {
                    const SymRec& target = env.syms[rr.target_id];
                    unsigned idx = target.section - SEC_FIRST_CUSTOM;
                    if (idx < nc && env.custom_secs[idx].merge_strings && target.linkage == LINK_STATIC) {
                        esym = target.section;
                        add += target.val;
                    }
                }
                if (is_std) {
                    elf_write_rela_64(rdata, rdpos + std_ex, (uint64_t)rr.offset,
                                      ((uint64_t)esym << 32) | elf_reloc_type(rr, env.compile_flags), add);
                } else {
                    Elf64_Rela_Dev* rcd = (Elf64_Rela_Dev*)(out + s_crela_off[cidx]);
                    elf_write_rela_64(rcd, s_dr_pos[tid], (uint64_t)rr.offset,
                                      ((uint64_t)esym << 32) | elf_reloc_type(rr, env.compile_flags), add);
                }
            }
            rdpos += std_tot;
            __syncthreads();
        }
    }

    // 5. Vectorized 128-bit Block Copy of .rodata, .data, and Custom Data Items
    elf_copy_block(out + s_rodata_off, env.rodata, env.rodata_size);
    elf_copy_block(out + s_data_off,   env.data,   env.data_size);
    uint32_t ncd = (env.cdata_items && env.num_cdata_items <= env.max_cdata_items)
                   ? env.num_cdata_items : (env.cdata_items ? env.max_cdata_items : 0u);
    for (uint32_t m = 0u; m < ncd; m++) {
        const CustomDataItem& it = env.cdata_items[m];
        if (it.sec_idx >= nc || it.data_off == UINT32_MAX || env.custom_secs[it.sec_idx].is_nobits) continue;
        elf_copy_block(out + s_csec_off[it.sec_idx] + it.sec_off, env.data + it.data_off, it.size);
    }
}

// ============================================================
// Stage 2B: Global 82-SM 1-Warp-Per-Function Code Copy & .rela.text Emission!
// Launched as <<<min((num_jobs + 3) / 4, 65535), 128>>> (4 warps/block = 1 warp/func)
// ============================================================
static __global__ void k_elf_emit_funcs(
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    uint32_t num_jobs,
    const uint8_t* __restrict__ d_code_arena,
    const RelocRec* __restrict__ d_reloc_arena,
    const ElfOutputDesc* __restrict__ d_out,
    uint8_t* __restrict__ d_elf_buf,
    const uint32_t* __restrict__ d_sym_to_elf_all,
    uint32_t max_syms_per_tu, uint32_t* failed = nullptr)
{
    uint32_t lane = threadIdx.x & 31u;
    uint32_t w_stride = gridDim.x * 4u;
    for (uint32_t j = blockIdx.x * 4u + (threadIdx.x >> 5); j < num_jobs; j += w_stride) {
        const FuncJob fj = d_jobs[j];
        if (fj.func_flags & (16u | 64u)) continue;
        uint32_t tu = fj.tu_id;
        const ElfOutputDesc eo = d_out[tu];
        if (eo.out_size == 0u) continue;
        const TuEnv& env = d_envs[tu];
        if (__ldg(&env.syms[fj.sym_id].section) != SEC_TEXT) continue; // custom exec handled in Stage 2A

        uint8_t* out = d_elf_buf + eo.out_off;

        // Coalesced 32-lane machine code copy into .text
        elf_copy_warp(out + eo.text_off + fj.text_sec_off,
                      d_code_arena + fj.code_off, fj.code_len, lane);

        // Coalesced 32-lane .rela.text emission (3x STG.E.64 per Rela!)
        uint32_t rcnt = fj.reloc_count;
        if (rcnt > 0u) {
            uint32_t rsec_off = (uint32_t)fj.error_code;
            Elf64_Rela_Dev* rdst = (Elf64_Rela_Dev*)(out + eo.relat_off) + rsec_off;
            const uint32_t* sym_map = d_sym_to_elf_all + (size_t)tu * max_syms_per_tu;
            for (uint32_t k = lane; k < rcnt; k += 32u) {
                const RelocRec rr = d_reloc_arena[fj.reloc_off + k];
                uint32_t esym = 0u; int64_t add = 0;
                elf_resolve_reloc(rr, sym_map, esym, add, min(env.num_syms,max_syms_per_tu), failed, tu);
                elf_write_rela_64(rdst, k, (uint64_t)(fj.text_sec_off + rr.offset),
                                  ((uint64_t)esym << 32) | elf_reloc_type(rr, env.compile_flags), add);
            }
        }
    }
}
