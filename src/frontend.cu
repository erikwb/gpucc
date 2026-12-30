#include "compiler_api.hpp"
#include "gpu_preprocess.cuh"
#include "gpu_lexer.cuh"
#include "gpu_struct_index.cuh"
#include "gpu_cxx.cuh"
#include "gpu_rust.cuh"
#include "gpu_expression_limits.cuh"

static __global__ void k_expression_limits(const uint8_t* kinds, uint32_t n, uint32_t* failed) {
    uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n && excessive_expression_run(kinds,i,n)) atomicExch(failed,1u);
}

static __global__ void k_cxx_lower(TokenStreamSoA ts, TuDesc* tu, bool short_wchar) {
    __shared__ gpu_cxx::Symbol symbols[gpu_cxx::max_symbols];
    gpu_cxx::Parser parser{ts, symbols};
    parser.short_wchar = short_wchar;
    if (parser.lower()) {
        tu->tok_count = ts.total_tokens;
        return;
    }
    tu->error_code = -1;
    if (parser.pos < ts.total_tokens && ts.d_kind[parser.pos] != TK_EOF) {
        uint32_t len = ts.d_len[parser.pos];
        if (len >= sizeof(tu->error_msg)) len = sizeof(tu->error_msg) - 1;
        for (uint32_t i = 0; i < len; ++i)
            tu->error_msg[i] = ts.d_src[ts.d_off[parser.pos] + i];
        tu->error_msg[len] = 0;
    } else tu->error_msg[0] = 0;
}

static LexDevBuf rust_cfg_buffer;

bool gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    const int8_t* d_tu_pch_id,
    std::vector<uint32_t>* dependencies, bool preprocess_only, FrontendLanguage language,
    bool short_wchar, const std::vector<uint32_t>& rust_cfg)
{
    bool tr = (getenv("GPUCC_TRACE") != nullptr);
    bool rust = language == FrontendLanguage::Rust;
    if (rust) {
        // Raw VFS mode packs exactly one source plus newline and NUL.
        // Keep the reusable stream independent of the daemon's VFS slab.
        if (num_tus != 1 || vfs.num_files != 1 || vfs.data_size < 2 ||
            vfs.data_size > rust_source_limit + 2 || preprocess_only || dependencies || d_tu_pch_id)
            return false;
        ts.pp_chunks = nullptr;
        ts.pp_offsets = nullptr;
        ts.pp_count = 0;
        ts.src_size = vfs.data_size;
        if (ts.src_cap < ts.src_size + 64) {
            if (ts.d_src) CUDA_CHECK(cudaFree(ts.d_src));
            ts.src_cap = ts.src_size + 64;
            CUDA_CHECK(cudaMalloc(&ts.d_src, ts.src_cap));
        }
        CUDA_CHECK(cudaMemcpy(ts.d_src, vfs.d_data, ts.src_size, cudaMemcpyDeviceToDevice));
    } else {
        if (tr) { fprintf(stderr, "[TRACE] PP start (tus=%u)\n", num_tus); fflush(stderr); }
        if (!run_gpu_preprocessor(vfs, d_tus, num_tus, ts, prof.gpu_preprocess_ms, false, d_tu_pch_id, dependencies,
                                  language == FrontendLanguage::Cxx && !preprocess_only ? gpu_cxx::source_tail : 0)) return false;
        if (tr) { fprintf(stderr, "[TRACE] PP done (%.2fms, pp_bytes=%u)\n", prof.gpu_preprocess_ms, ts.src_size); fflush(stderr); }
    }
    prof.total_pp_bytes = ts.src_size;
    if (preprocess_only) return true;
    run_gpu_data_parallel_lexer(ts, d_tus, num_tus, prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, !rust);
    if (tr) { fprintf(stderr, "[TRACE] Lex done (dfa=%.2fms tok=%.2fms tokens=%u)\n", prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, ts.total_tokens); fflush(stderr); }
    if (rust) {
        // Configurations belong to the request, independent of VFS cache hits.
        uint32_t* cfg = nullptr;
        if (!rust_cfg.empty()) {
            cfg = rust_cfg_buffer.ensure<uint32_t>(rust_cfg.size());
            CUDA_CHECK(cudaMemcpy(cfg, rust_cfg.data(), rust_cfg.size()*sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
        gpu_rust::k_lower<<<1,1>>>(ts, d_tus, cfg);
        TuDesc result;
        CUDA_CHECK(cudaMemcpy(&result, d_tus, sizeof(result), cudaMemcpyDeviceToHost));
        if (result.error_code) {
            fprintf(stderr, "gpucc: AArch64: unsupported Rust syntax or type at line %u\n", result.error_line);
            return false;
        }
        ts.total_tokens = result.tok_count;
    } else if (language == FrontendLanguage::Cxx) {
        if (num_tus != 1) return false;
        k_cxx_lower<<<1,1>>>(ts, d_tus, short_wchar);
        TuDesc result;
        CUDA_CHECK(cudaMemcpy(&result, d_tus, sizeof(result), cudaMemcpyDeviceToHost));
        if (result.error_code) {
            fprintf(stderr, "gpucc: AArch64: unsupported C++17 syntax near '%s'\n",
                    result.error_msg[0] ? result.error_msg : "end of input");
            return false;
        }
        ts.total_tokens = result.tok_count;
    }
    // Reuse the indexer's counter before its first pass resets it.
    if (ts.total_tokens>=66) {
        auto* failed=g_idx_cache.num_eofs.ensure<uint32_t>(2);
        CUDA_CHECK(cudaMemsetAsync(failed,0,sizeof(uint32_t)));
        k_expression_limits<<<(ts.total_tokens+255)/256,256>>>(ts.d_kind,ts.total_tokens,failed);
        CUDA_CHECK(cudaGetLastError());
        uint32_t exhausted;
        CUDA_CHECK(cudaMemcpy(&exhausted,failed,sizeof(exhausted),cudaMemcpyDeviceToHost));
        if (exhausted) {
            fprintf(stderr,"gpucc: expression nesting capacity exceeded\n");
            return false;
        }
    }
    run_gpu_structural_indexer(ts, d_tus, num_tus, prof.gpu_struct_idx_ms);
    prof.total_tokens = ts.total_tokens;
    if (tr) { fprintf(stderr, "[TRACE] Idx done (%.2fms)\n", prof.gpu_struct_idx_ms); fflush(stderr); }
    return true;
}

bool gpu_run_frontend_pchs(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    TokenStreamSoA& pch_ts,
    double& out_ms,
    std::vector<uint32_t>* dependencies,
    const std::vector<uint64_t>* priv_hashes,
    std::vector<uint8_t>* out_pch_leaked)
{
    double m_pp = 0, m_dfa = 0, m_tok = 0, m_idx = 0;
    if (!run_gpu_preprocessor(vfs, d_pch_tus, num_pchs, pch_ts, m_pp, true, nullptr, dependencies, 0, priv_hashes, out_pch_leaked)) {
        if (dependencies) dependencies->clear();
        if (out_pch_leaked) out_pch_leaked->clear();
        pch_ts.total_tokens = 0;
        out_ms = m_pp;
        return false;
    }
    // pp_chunks / pp_offsets are borrowed from GpuPpCache and may be reallocated
    // on the first TU wave; PCH token streams never read them.
    pch_ts.pp_chunks  = nullptr;
    pch_ts.pp_offsets = nullptr;
    pch_ts.pp_count   = 0;
    run_gpu_data_parallel_lexer(pch_ts, d_pch_tus, num_pchs, m_dfa, m_tok);
    run_gpu_structural_indexer(pch_ts, d_pch_tus, num_pchs, m_idx);
    out_ms = m_pp + m_dfa + m_tok + m_idx;
    return true;
}

void gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    double& out_ms)
{
    out_ms = 0.0;
    uint32_t K = (uint32_t)synth_pch_fids.size();
    if (K == 0) return;
    std::vector<TuDesc> h_ptus(K);
    for (uint32_t k = 0; k < K; k++) {
        memset(&h_ptus[k], 0, sizeof(TuDesc));
        h_ptus[k].tu_id = k;
        h_ptus[k].vfs_file_id = synth_pch_fids[k];
    }
    TuDesc* d_ptus = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptus, sizeof(TuDesc) * K));
    CUDA_CHECK(cudaMemcpy(d_ptus, h_ptus.data(), sizeof(TuDesc) * K, cudaMemcpyHostToDevice));
    run_gpu_pp_refresh_pch_states(vfs, d_ptus, K, out_ms);
    cudaFree(d_ptus);
}

void gpu_frontend_invalidate_pp_cache() {
    pp_invalidate_cache();
}

void gpu_frontend_release_cache() {
    pp_release_cache();
    lex_release_cache();
    rust_cfg_buffer.release();
    idx_release_cache();
}
