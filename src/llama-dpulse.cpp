#include "llama.h"
#include "llama-context.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct dpulse_seq_gpu {
    ggml_context         * ctx = nullptr;
    ggml_backend_buffer_t  buf = nullptr;

    // Persistent backend state:
    // - k_eh_win[2]: [hd, nkv, W] F32 (post attn_norm -> wk (+lora_k) -> attn_k_norm, pre-RoPE)
    // - v_eh_win[2]: [hd, nkv, W] F32 (post attn_norm -> wv (+lora_v))
    // - k_u_prefix:  [hd, nkv, R] F32 (pre-RoPE'd at positions 0..R-1)
    // - v_u_prefix:  [hd, nkv, R] F32
    // - coarse_k/v:  [coarse_hd, coarse_kv, max_coarse] F16 (0.125 KB/tok = 32x smaller than MTP KV!)
    // - pos_iota:    [R + W + max_draft_k] I32 (0, 1, 2, ...)
    // - mask_full:   [R + W + max_draft_k, 1, nh] F32 (coarse_attn_bias for 0..R-1, 0.0 for >= R)
    ggml_tensor * k_eh_win[2] = { nullptr, nullptr };
    ggml_tensor * v_eh_win[2] = { nullptr, nullptr };
    ggml_tensor * pending[2]  = { nullptr, nullptr }; // [d_coarse/2, chunk_size_enc] F32
    ggml_tensor * h_last      = nullptr;              // [d_model, 1] F32 (stores fused f_last in v3)
    ggml_tensor * k_u_prefix  = nullptr;              // [hd, nkv, prefix_len] F32
    ggml_tensor * v_u_prefix  = nullptr;              // [hd, nkv, prefix_len] F32
    ggml_tensor * pos_iota    = nullptr;              // [max_pos] I32
    ggml_tensor * mask_full   = nullptr;              // [max_pos, 1, nh] F32
    std::vector<ggml_tensor *> mask_steady;           // [R + W + j + 1, 1, nh] F32
    std::vector<ggml_tensor *> coarse_k;              // [coarse_hd, coarse_kv, max_coarse] F16
    std::vector<ggml_tensor *> coarse_v;              // [coarse_hd, coarse_kv, max_coarse] F16

    int32_t eh_idx     = 0;
    int32_t p_idx      = 0;
    int32_t w_cur      = 0;
    int32_t p_cur      = 0;
    int32_t n_coarse   = 0;
    int32_t max_coarse = 0;
    int32_t max_pos    = 0;
    bool    has_h_last = false;

    int32_t d_model         = 0;
    int32_t n_heads         = 0;
    int32_t n_kv_heads      = 0;
    int32_t head_dim        = 0;
    int32_t d_coarse        = 0;
    int32_t local_win       = 0;
    int32_t chunk_size_enc  = 0;
    int32_t prefix_len      = 0;
    int32_t max_draft_k     = 0;
    int32_t n_coarse_layers = 0;
    int32_t coarse_kv_heads = 0;
    int32_t coarse_head_dim = 0;

    void free_all() {
        if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
        k_eh_win[0] = k_eh_win[1] = nullptr;
        v_eh_win[0] = v_eh_win[1] = nullptr;
        pending[0] = pending[1] = nullptr;
        h_last = k_u_prefix = v_u_prefix = pos_iota = mask_full = nullptr;
        mask_steady.clear();
        coarse_k.clear();
        coarse_v.clear();
        eh_idx = p_idx = w_cur = p_cur = n_coarse = 0;
        has_h_last = false;
    }

    ~dpulse_seq_gpu() { free_all(); }
};

struct dpulse_ctx_state {
    ggml_backend_t       bk        = nullptr;
    ggml_backend_sched_t sched     = nullptr;
    ggml_gallocr_t       gallocr   = nullptr;
    bool                 direct_bk = false;

    ggml_context         * sub_ctx     = nullptr;
    ggml_backend_buffer_t  sub_buf     = nullptr;
    ggml_tensor          * output_sub  = nullptr;
    const ggml_tensor    * cached_d2t  = nullptr;
    const ggml_tensor    * cached_out  = nullptr;

    std::vector<uint8_t> gmem;
    std::unordered_map<llama_seq_id, std::unique_ptr<dpulse_seq_gpu>> seqs;

    void free_sub() {
        if (sub_buf) { ggml_backend_buffer_free(sub_buf); sub_buf = nullptr; }
        if (sub_ctx) { ggml_free(sub_ctx); sub_ctx = nullptr; }
        output_sub = nullptr;
        cached_d2t = nullptr;
        cached_out = nullptr;
    }

    ~dpulse_ctx_state() {
        seqs.clear();
        free_sub();
        if (gallocr) { ggml_gallocr_free(gallocr); gallocr = nullptr; }
        if (sched)   { ggml_backend_sched_free(sched); sched = nullptr; }
    }
};

static std::mutex g_dpulse_mtx;
static std::unordered_map<const llama_context *, std::unique_ptr<dpulse_ctx_state>> g_dpulse_states;

static ggml_tensor * get_target_lm_head(const llama_model & model) {
    return model.output ? model.output : model.tok_embd;
}

static ggml_backend_t pick_dpulse_backend(const llama_context * ctx_tgt, const ggml_tensor * ref_tensor) {
    const auto & bks = ctx_tgt->get_backends();
    if (ref_tensor && ref_tensor->buffer) {
        if (ggml_backend_buffer_is_host(ref_tensor->buffer)) {
            for (const auto & b : bks) {
                ggml_backend_dev_t d = ggml_backend_get_device(b.get());
                if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) return b.get();
            }
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(ref_tensor->buffer));
        if (dev != nullptr) {
            for (const auto & b : bks) {
                if (ggml_backend_get_device(b.get()) == dev) return b.get();
            }
        }
    }
    return bks.empty() ? nullptr : bks[0].get();
}

static bool tensor_on_backend(const ggml_tensor * t, ggml_backend_t bk) {
    if (!t || !t->buffer || !bk) return false;
    return ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) == ggml_backend_get_device(bk);
}

static const llama_layer * get_target_draft_layer(const llama_model & model, const llama_dpulse_params * params) {
    if (params->version >= 3) {
        // MTP-FREE: reuse an ORIGINAL base model full-attention layer (e.g. blk.31)
        const uint32_t il = (params->target_layer_idx >= 0)
            ? (uint32_t) params->target_layer_idx
            : (model.hparams.n_layer() - 1);
        if (il >= model.hparams.n_layer() || il >= model.layers.size()) return nullptr;
        const auto & blk = model.layers[il];
        if (!blk.wq || !blk.wk || !blk.wv || !blk.wo || !blk.ffn_gate || !blk.ffn_up || !blk.ffn_down) {
            return nullptr;
        }
        return &blk;
    }
    // Legacy v2 fallback (MTP layer)
    const uint32_t il = model.hparams.n_layer();
    if (il >= model.layers.size()) return nullptr;
    const auto & blk = model.layers[il];
    if (!blk.nextn.eh_proj || !blk.nextn.enorm || !blk.nextn.hnorm || !blk.wq || !blk.wo) {
        return nullptr;
    }
    return &blk;
}

static dpulse_ctx_state & get_or_init_state(const llama_context * ctx_tgt, const llama_dpulse_params * params) {
    auto & ptr = g_dpulse_states[ctx_tgt];
    if (!ptr) {
        ptr = std::make_unique<dpulse_ctx_state>();
        const auto & model = ctx_tgt->get_model();
        const llama_layer * blk = get_target_draft_layer(model, params);
        ggml_tensor * lm_head = get_target_lm_head(model);
        ptr->bk = pick_dpulse_backend(ctx_tgt, lm_head);

        const bool eh_ok = (params->version >= 3)
            ? (params->eh_proj != nullptr && tensor_on_backend(params->eh_proj, ptr->bk))
            : (blk != nullptr && tensor_on_backend(blk->nextn.eh_proj, ptr->bk));
        const bool tap_ok = (params->version < 3 || params->n_tap_layers <= 0)
            ? true
            : (ctx_tgt->get_layer_inp_dev() == nullptr || tensor_on_backend(ctx_tgt->get_layer_inp_dev(), ptr->bk));

        const bool all_same =
            ptr->bk != nullptr &&
            blk != nullptr &&
            eh_ok &&
            tap_ok &&
            tensor_on_backend(model.tok_embd, ptr->bk) &&
            tensor_on_backend(lm_head, ptr->bk) &&
            tensor_on_backend(blk->wq, ptr->bk) &&
            tensor_on_backend(params->eh_down, ptr->bk) &&
            tensor_on_backend(params->lat_down, ptr->bk) &&
            (ctx_tgt->get_h_nextn_dev() == nullptr || tensor_on_backend(ctx_tgt->get_h_nextn_dev(), ptr->bk));

        if (all_same) {
            ptr->direct_bk = true;
            ptr->gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ptr->bk));
        } else {
            ptr->direct_bk = false;
            const auto & bks = ctx_tgt->get_backends();
            std::vector<ggml_backend_t> raw_bks;
            raw_bks.reserve(bks.size());
            for (const auto & b : bks) raw_bks.push_back(b.get());
            ptr->sched = ggml_backend_sched_new(raw_bks.data(), nullptr, (int) raw_bks.size(), 4096, false, true);
        }
        const size_t max_nodes = 4096;
        ptr->gmem.resize(ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false));
    }
    return *ptr;
}

static ggml_tensor * get_or_build_output_sub(
        dpulse_ctx_state & st,
        const llama_model & model,
        const llama_dpulse_params * params) {
    ggml_tensor * full_out = get_target_lm_head(model);
    if (!params->d2t || !params->d2t_host || params->d2t_size <= 0) {
        return full_out;
    }
    if (st.output_sub && st.cached_d2t == params->d2t && st.cached_out == full_out) {
        return st.output_sub;
    }

    st.free_sub();
    const int64_t ne0    = full_out->ne[0];
    const int64_t v_full = full_out->ne[1];
    const int64_t v_sub  = params->d2t_size;
    const size_t  row_sz = ggml_row_size(full_out->type, ne0);

    std::vector<uint8_t> full_host(ggml_nbytes(full_out));
    ggml_backend_tensor_get(full_out, full_host.data(), 0, full_host.size());

    std::vector<uint8_t> sub_host((size_t) v_sub * row_sz, 0);
    for (int64_t i = 0; i < v_sub; ++i) {
        const int32_t tok = params->d2t_host[i];
        if (tok >= 0 && tok < v_full) {
            std::memcpy(sub_host.data() + (size_t) i * row_sz,
                        full_host.data() + (size_t) tok * row_sz,
                        row_sz);
        }
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, true };
    st.sub_ctx = ggml_init(ip);
    st.output_sub = ggml_new_tensor_2d(st.sub_ctx, full_out->type, ne0, v_sub);
    ggml_set_name(st.output_sub, "dpulse_output_sub");
    st.sub_buf = ggml_backend_alloc_ctx_tensors(st.sub_ctx, st.bk);
    ggml_backend_tensor_set(st.output_sub, sub_host.data(), 0, sub_host.size());

    st.cached_d2t = params->d2t;
    st.cached_out = full_out;
    return st.output_sub;
}

static dpulse_seq_gpu & get_or_alloc_seq(
        dpulse_ctx_state & st,
        const llama_context * ctx_tgt,
        const llama_dpulse_params * p,
        llama_seq_id seq_id) {
    auto & ptr = st.seqs[seq_id];
    const int32_t n_ctx      = (int32_t) ctx_tgt->n_ctx();
    const int32_t max_coarse = std::max<int32_t>(64, (n_ctx + p->chunk_size_enc - 1) / p->chunk_size_enc + 4);
    const int32_t max_pos    = p->prefix_len + p->local_win + p->max_draft_k + 4;

    if (!ptr ||
        ptr->d_model != p->d_model ||
        ptr->n_heads != p->n_heads ||
        ptr->n_kv_heads != p->n_kv_heads ||
        ptr->head_dim != p->head_dim ||
        ptr->d_coarse != p->d_coarse ||
        ptr->local_win != p->local_win ||
        ptr->chunk_size_enc != p->chunk_size_enc ||
        ptr->prefix_len != p->prefix_len ||
        ptr->max_draft_k != p->max_draft_k ||
        ptr->n_coarse_layers != p->n_coarse_layers ||
        ptr->coarse_kv_heads != p->coarse_kv_heads ||
        ptr->coarse_head_dim != p->coarse_head_dim ||
        ptr->max_coarse < max_coarse ||
        ptr->max_pos < max_pos) {
        ptr = std::make_unique<dpulse_seq_gpu>();
        ptr->d_model         = p->d_model;
        ptr->n_heads         = p->n_heads;
        ptr->n_kv_heads      = p->n_kv_heads;
        ptr->head_dim        = p->head_dim;
        ptr->d_coarse        = p->d_coarse;
        ptr->local_win       = p->local_win;
        ptr->chunk_size_enc  = p->chunk_size_enc;
        ptr->prefix_len      = p->prefix_len;
        ptr->max_draft_k     = p->max_draft_k;
        ptr->n_coarse_layers = p->n_coarse_layers;
        ptr->coarse_kv_heads = p->coarse_kv_heads;
        ptr->coarse_head_dim = p->coarse_head_dim;
        ptr->max_coarse      = max_coarse;
        ptr->max_pos         = max_pos;

        const size_t n_t = 16 + (size_t) p->max_draft_k + (size_t) p->n_coarse_layers * 2;
        ggml_init_params ip = { ggml_tensor_overhead() * n_t + 1024, nullptr, true };
        ptr->ctx = ggml_init(ip);

        ptr->k_eh_win[0] = ggml_new_tensor_3d(ptr->ctx, GGML_TYPE_F32, p->head_dim, p->n_kv_heads, p->local_win);
        ptr->k_eh_win[1] = ggml_new_tensor_3d(ptr->ctx, GGML_TYPE_F32, p->head_dim, p->n_kv_heads, p->local_win);
        ptr->v_eh_win[0] = ggml_new_tensor_3d(ptr->ctx, GGML_TYPE_F32, p->head_dim, p->n_kv_heads, p->local_win);
        ptr->v_eh_win[1] = ggml_new_tensor_3d(ptr->ctx, GGML_TYPE_F32, p->head_dim, p->n_kv_heads, p->local_win);
        ptr->pending[0]  = ggml_new_tensor_2d(ptr->ctx, GGML_TYPE_F32, p->d_coarse / 2, p->chunk_size_enc);
        ptr->pending[1]  = ggml_new_tensor_2d(ptr->ctx, GGML_TYPE_F32, p->d_coarse / 2, p->chunk_size_enc);
        ptr->h_last      = ggml_new_tensor_2d(ptr->ctx, GGML_TYPE_F32, p->d_model, 1);
        ptr->k_u_prefix  = ggml_new_tensor_3d(ptr->ctx, GGML_TYPE_F32, p->head_dim, p->n_kv_heads, p->prefix_len);
        ptr->v_u_prefix  = ggml_new_tensor_3d(ptr->ctx, GGML_TYPE_F32, p->head_dim, p->n_kv_heads, p->prefix_len);
        ptr->pos_iota    = ggml_new_tensor_1d(ptr->ctx, GGML_TYPE_I32, max_pos);
        ptr->mask_full   = ggml_new_tensor_3d(ptr->ctx, GGML_TYPE_F32, max_pos, 1, p->n_heads);

        ptr->mask_steady.resize((size_t) p->max_draft_k);
        for (int32_t j = 0; j < p->max_draft_k; ++j) {
            ptr->mask_steady[j] = ggml_new_tensor_3d(ptr->ctx, GGML_TYPE_F32, p->prefix_len + p->local_win + j + 1, 1, p->n_heads);
        }

        // Compact F16 coarse KV cache (0.125 KB/tok for d_coarse=512, C_enc=4 -> 32x smaller than MTP KV)
        ptr->coarse_k.resize((size_t) p->n_coarse_layers);
        ptr->coarse_v.resize((size_t) p->n_coarse_layers);
        for (int32_t l = 0; l < p->n_coarse_layers; ++l) {
            ptr->coarse_k[l] = ggml_new_tensor_3d(ptr->ctx, GGML_TYPE_F16, p->coarse_head_dim, p->coarse_kv_heads, max_coarse);
            ptr->coarse_v[l] = ggml_new_tensor_3d(ptr->ctx, GGML_TYPE_F16, p->coarse_head_dim, p->coarse_kv_heads, max_coarse);
        }

        ptr->buf = ggml_backend_alloc_ctx_tensors(ptr->ctx, st.bk);
        ggml_backend_buffer_clear(ptr->buf, 0);

        std::vector<int32_t> iota(max_pos);
        for (int32_t i = 0; i < max_pos; ++i) iota[i] = i;
        ggml_backend_tensor_set(ptr->pos_iota, iota.data(), 0, iota.size() * sizeof(int32_t));

        auto fill_mask = [&](ggml_tensor * dst, int32_t lall) {
            std::vector<float> mh((size_t) lall * (size_t) p->n_heads, 0.0f);
            for (int32_t h = 0; h < p->n_heads; ++h) {
                const float cb = p->coarse_attn_bias_host ? p->coarse_attn_bias_host[h] : -4.0f;
                for (int32_t r = 0; r < p->prefix_len; ++r) {
                    mh[(size_t) h * lall + r] = cb;
                }
            }
            ggml_backend_tensor_set(dst, mh.data(), 0, mh.size() * sizeof(float));
        };
        fill_mask(ptr->mask_full, max_pos);
        for (int32_t j = 0; j < p->max_draft_k; ++j) {
            fill_mask(ptr->mask_steady[j], p->prefix_len + p->local_win + j + 1);
        }
    }
    return *ptr;
}

static ggml_tensor * build_rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    ggml_tensor * cur = ggml_rms_norm(ctx, x, eps);
    return w ? ggml_mul(ctx, cur, w) : cur;
}

static ggml_tensor * apply_lora_add(
        ggml_context * ctx,
        ggml_tensor * base,
        ggml_tensor * x,
        ggml_tensor * w_down,
        ggml_tensor * w_up,
        float         gate) {
    if (std::fabs(gate) < 1e-6f) return base;
    ggml_tensor * d = ggml_mul_mat(ctx, w_up, ggml_mul_mat(ctx, w_down, x));
    if (std::fabs(gate - 1.0f) > 1e-6f) {
        d = ggml_scale(ctx, d, gate);
    }
    return ggml_add(ctx, base, d);
}

static ggml_tensor * apply_lora_up_add(
        ggml_context * ctx,
        ggml_tensor * base,
        ggml_tensor * down_out,
        ggml_tensor * w_up,
        float         gate) {
    if (std::fabs(gate) < 1e-6f) return base;
    ggml_tensor * d = ggml_mul_mat(ctx, w_up, down_out);
    if (std::fabs(gate - 1.0f) > 1e-6f) {
        d = ggml_scale(ctx, d, gate);
    }
    return ggml_add(ctx, base, d);
}

static ggml_tensor * build_fuse_eh(
        ggml_context * ctx,
        ggml_tensor * e,
        ggml_tensor * h,
        const llama_layer * blk,
        const llama_dpulse_params * params,
        float tgt_eps) {
    if (params->version >= 3) {
        const float eps = params->rms_norm_eps;
        ggml_tensor * en = build_rms_norm(ctx, e, params->eh_enorm, eps);
        ggml_tensor * hn = build_rms_norm(ctx, h, params->eh_hnorm, eps);
        ggml_tensor * eh = ggml_mul_mat(ctx, params->eh_proj, ggml_concat(ctx, en, hn, 0));
        eh = ggml_add(ctx, eh, ggml_mul(ctx, en, params->eh_skip_e));
        eh = ggml_add(ctx, eh, ggml_mul(ctx, hn, params->eh_skip_h));
        if (params->eh_ff_norm && params->eh_ff_down && (params->eh_ff_gu || (params->eh_ff_gate && params->eh_ff_up))) {
            ggml_tensor * fn = build_rms_norm(ctx, eh, params->eh_ff_norm, eps);
            ggml_tensor * act = params->eh_ff_gu
                ? ggml_swiglu(ctx, ggml_mul_mat(ctx, params->eh_ff_gu, fn))
                : ggml_swiglu_split(ctx, ggml_mul_mat(ctx, params->eh_ff_gate, fn), ggml_mul_mat(ctx, params->eh_ff_up, fn));
            eh = ggml_add(ctx, eh, ggml_mul_mat(ctx, params->eh_ff_down, act));
        }
        return eh;
    }
    ggml_tensor * en = build_rms_norm(ctx, e, blk->nextn.enorm, tgt_eps);
    ggml_tensor * hn = build_rms_norm(ctx, h, blk->nextn.hnorm, tgt_eps);
    return ggml_mul_mat(ctx, blk->nextn.eh_proj, ggml_concat(ctx, en, hn, 0));
}

static ggml_tensor * build_gqa_attn(
        ggml_context * ctx,
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * mask,
        int32_t       hd,
        int32_t       n_heads,
        int32_t       n_q) {
    ggml_tensor * qp  = ggml_permute(ctx, q, 0, 2, 1, 3);
    ggml_tensor * kp  = ggml_permute(ctx, k, 0, 2, 1, 3);
    ggml_tensor * kq  = ggml_mul_mat(ctx, kp, qp);
    kq = ggml_soft_max_ext(ctx, kq, mask, 1.0f / std::sqrt((float) hd), 0.0f);

    ggml_tensor * vt  = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));
    ggml_tensor * kqv = ggml_mul_mat(ctx, vt, kq);
    ggml_tensor * merged = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3));
    return ggml_reshape_2d(ctx, merged, (int64_t) hd * n_heads, n_q);
}

static bool exec_graph(dpulse_ctx_state & st, ggml_cgraph * gf, const std::function<void()> & set_inputs) {
    if (st.direct_bk) {
        if (!ggml_gallocr_alloc_graph(st.gallocr, gf)) return false;
        set_inputs();
        return ggml_backend_graph_compute(st.bk, gf) == GGML_STATUS_SUCCESS;
    } else {
        ggml_backend_sched_reset(st.sched);
        if (!ggml_backend_sched_alloc_graph(st.sched, gf)) return false;
        set_inputs();
        return ggml_backend_sched_graph_compute(st.sched, gf) == GGML_STATUS_SUCCESS;
    }
}

static std::pair<ggml_tensor *, ggml_tensor *> build_converter_kv_into(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * x_coarse,
        const llama_dpulse_params * p,
        const llama_layer * blk,
        float tgt_eps,
        dpulse_seq_gpu & seq) {
    const int32_t R = p->prefix_len;
    ggml_tensor * u = build_rms_norm(ctx, x_coarse, p->conv_in_norm, p->rms_norm_eps);
    u = ggml_mul_mat(ctx, p->conv_proj, u);
    u = ggml_reshape_2d(ctx, u, p->d_model, R);
    u = build_rms_norm(ctx, u, p->conv_out_norm, p->rms_norm_eps);

    ggml_tensor * u_an = build_rms_norm(ctx, u, blk->attn_norm, tgt_eps);
    ggml_tensor * ku_l = ggml_mul_mat(ctx, blk->wk, u_an);
    ggml_tensor * vu_l = ggml_mul_mat(ctx, blk->wv, u_an);
    if (p->version >= 3) {
        if (p->lora_qkv_down) {
            ggml_tensor * qkv_d = ggml_mul_mat(ctx, p->lora_qkv_down, u_an);
            const int64_t r = qkv_d->ne[0] / 3;
            ggml_tensor * kd = ggml_cont(ctx, ggml_view_2d(ctx, qkv_d, r, R, qkv_d->nb[1], (size_t) r * sizeof(float)));
            ggml_tensor * vd = ggml_cont(ctx, ggml_view_2d(ctx, qkv_d, r, R, qkv_d->nb[1], (size_t) (2 * r) * sizeof(float)));
            ku_l = apply_lora_up_add(ctx, ku_l, kd, p->lora_k_up, 1.0f);
            vu_l = apply_lora_up_add(ctx, vu_l, vd, p->lora_v_up, 1.0f);
        } else {
            ku_l = apply_lora_add(ctx, ku_l, u_an, p->lora_k_down, p->lora_k_up, 1.0f);
            vu_l = apply_lora_add(ctx, vu_l, u_an, p->lora_v_down, p->lora_v_up, 1.0f);
        }
    }
    ggml_tensor * ku = ggml_reshape_3d(ctx, ku_l, p->head_dim, p->n_kv_heads, R);
    ggml_tensor * vu = ggml_reshape_3d(ctx, vu_l, p->head_dim, p->n_kv_heads, R);
    if (blk->attn_k_norm) {
        ku = build_rms_norm(ctx, ku, blk->attn_k_norm, tgt_eps);
    }

    ggml_tensor * pos_r = ggml_view_1d(ctx, seq.pos_iota, R, 0);
    ku = ggml_rope_ext(ctx, ku, pos_r, nullptr, p->n_rot, GGML_ROPE_TYPE_NEOX, 0,
                       p->target_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    ggml_build_forward_expand(gf, ggml_cpy(ctx, ku, seq.k_u_prefix));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, vu, seq.v_u_prefix));
    return { ku, vu };
}

struct ingest_build_result {
    ggml_tensor * h_host_in_t    = nullptr;
    const float * h_host_src     = nullptr;
    size_t        h_host_nbytes  = 0;

    ggml_tensor * tap0_host_in_t = nullptr;
    const float * tap0_host_src  = nullptr;
    ggml_tensor * tap1_host_in_t = nullptr;
    const float * tap1_host_src  = nullptr;
    size_t        tap_host_nbytes = 0;

    ggml_tensor * tok_ids_t      = nullptr;
    ggml_tensor * pos_coarse_t   = nullptr;
    ggml_tensor * mask_coarse_t  = nullptr;
    std::vector<int32_t> tok_ids_host;
    std::vector<int32_t> pos_coarse_host;
    std::vector<float>   mask_coarse_host;

    ggml_tensor * k_u_cur  = nullptr;
    ggml_tensor * v_u_cur  = nullptr;
    ggml_tensor * k_eh_cur = nullptr;
    ggml_tensor * v_eh_cur = nullptr;
    ggml_tensor * h_last_c = nullptr;

    int32_t eh_dst_idx = 0;
    int32_t p_dst_idx  = 0;
    int32_t new_w_cur  = 0;
    int32_t new_p_cur  = 0;
    int32_t m_coarse   = 0;
    int32_t n_eh       = 0;
};

static ingest_build_result build_ingest_nodes(
        ggml_context * ctx,
        ggml_cgraph * gf,
        const llama_context * ctx_tgt,
        const llama_model & model,
        const llama_layer * blk,
        ggml_tensor * h_dev,
        const float * h_host,
        ggml_tensor * layer_dev,
        const llama_dpulse_params * params,
        dpulse_seq_gpu & seq,
        int32_t row0,
        int32_t n_rows,
        const llama_token * tokens) {
    ingest_build_result res;
    const int32_t D       = params->d_model;
    const int32_t hd      = params->head_dim;
    const int32_t nkv     = params->n_kv_heads;
    const int32_t Dc      = params->d_coarse;
    const int32_t Dhalf   = Dc / 2;
    const int32_t W       = params->local_win;
    const int32_t C_enc   = params->chunk_size_enc;
    const float   eps     = params->rms_norm_eps;
    const float   tgt_eps = model.hparams.f_norm_rms_eps;

    ggml_tensor * h_high_all = nullptr;
    if (h_dev) {
        h_high_all = ggml_view_2d(ctx, h_dev, D, n_rows, h_dev->nb[1], (size_t) row0 * h_dev->nb[1]);
    } else {
        res.h_host_in_t   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, n_rows);
        ggml_set_input(res.h_host_in_t);
        res.h_host_src    = h_host + (size_t) row0 * (size_t) D;
        res.h_host_nbytes = (size_t) n_rows * (size_t) D * sizeof(float);
        h_high_all        = res.h_host_in_t;
    }

    // In v3 (MTP-free), compute multi-scale fused target hidden states f_new[0..n_rows-1]
    ggml_tensor * f_all = h_high_all;
    if (params->version >= 3 && params->n_tap_layers >= 2) {
        ggml_tensor * h_0 = nullptr;
        ggml_tensor * h_1 = nullptr;
        if (layer_dev) {
            const size_t base_off = (size_t) row0 * layer_dev->nb[1];
            const size_t col_sz   = (size_t) D * ggml_element_size(layer_dev);
            h_0 = ggml_cont(ctx, ggml_view_2d(ctx, layer_dev, D, n_rows, layer_dev->nb[1], base_off + 0 * col_sz));
            h_1 = ggml_cont(ctx, ggml_view_2d(ctx, layer_dev, D, n_rows, layer_dev->nb[1], base_off + 1 * col_sz));
        } else {
            const float * t0_ptr = llama_get_embeddings_layer_inp(const_cast<llama_context *>(ctx_tgt), (uint32_t) params->tap_layers[0]);
            const float * t1_ptr = llama_get_embeddings_layer_inp(const_cast<llama_context *>(ctx_tgt), (uint32_t) params->tap_layers[1]);
            res.tap0_host_in_t  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, n_rows);
            res.tap1_host_in_t  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, n_rows);
            ggml_set_input(res.tap0_host_in_t);
            ggml_set_input(res.tap1_host_in_t);
            res.tap0_host_src   = t0_ptr + (size_t) row0 * (size_t) D;
            res.tap1_host_src   = t1_ptr + (size_t) row0 * (size_t) D;
            res.tap_host_nbytes = (size_t) n_rows * (size_t) D * sizeof(float);
            h_0 = res.tap0_host_in_t;
            h_1 = res.tap1_host_in_t;
        }
        ggml_tensor * z0 = ggml_mul_mat(ctx, params->fh_w0, build_rms_norm(ctx, h_0,        params->fh_norm_0, eps));
        ggml_tensor * z1 = ggml_mul_mat(ctx, params->fh_w1, build_rms_norm(ctx, h_1,        params->fh_norm_1, eps));
        ggml_tensor * zh = ggml_mul_mat(ctx, params->fh_wh, build_rms_norm(ctx, h_high_all, params->fh_norm_h, eps));
        ggml_tensor * z  = ggml_silu(ctx, ggml_add(ctx, ggml_add(ctx, z0, z1), zh));
        ggml_tensor * hr = build_rms_norm(ctx, h_high_all, params->fh_norm_res, eps);
        f_all = ggml_add(ctx, hr, ggml_mul_mat(ctx, params->fh_up, z));
    }

    res.n_eh       = seq.has_h_last ? n_rows : (n_rows - 1);
    const int32_t eh_src_idx = seq.eh_idx;
    res.eh_dst_idx = 1 - seq.eh_idx;
    const int32_t p_src_idx  = seq.p_idx;
    res.p_dst_idx  = 1 - seq.p_idx;

    res.new_w_cur = seq.w_cur;
    res.new_p_cur = seq.p_cur;
    res.k_u_cur   = seq.k_u_prefix;
    res.v_u_cur   = seq.v_u_prefix;
    if (seq.w_cur > 0) {
        res.k_eh_cur = ggml_view_3d(ctx, seq.k_eh_win[eh_src_idx], hd, nkv, seq.w_cur,
                                    seq.k_eh_win[eh_src_idx]->nb[1], seq.k_eh_win[eh_src_idx]->nb[2], 0);
        res.v_eh_cur = ggml_view_3d(ctx, seq.v_eh_win[eh_src_idx], hd, nkv, seq.w_cur,
                                    seq.v_eh_win[eh_src_idx]->nb[1], seq.v_eh_win[eh_src_idx]->nb[2], 0);
    }

    if (res.n_eh > 0) {
        res.tok_ids_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, res.n_eh);
        ggml_set_input(res.tok_ids_t);
        res.tok_ids_host.resize((size_t) res.n_eh);
        const int32_t tok_off = seq.has_h_last ? 0 : 1;
        for (int32_t i = 0; i < res.n_eh; ++i) res.tok_ids_host[i] = (int32_t) tokens[tok_off + i];

        ggml_tensor * e_new = ggml_get_rows(ctx, model.tok_embd, res.tok_ids_t);

        ggml_tensor * h_prev = nullptr;
        if (seq.has_h_last) {
            if (n_rows == 1) {
                h_prev = seq.h_last;
            } else {
                ggml_tensor * f_slice = ggml_view_2d(ctx, f_all, D, n_rows - 1, f_all->nb[1], 0);
                h_prev = ggml_concat(ctx, seq.h_last, f_slice, 1);
            }
        } else {
            h_prev = ggml_view_2d(ctx, f_all, D, res.n_eh, f_all->nb[1], 0);
        }

        ggml_tensor * eh_new = build_fuse_eh(ctx, e_new, h_prev, blk, params, tgt_eps);

        // Project ONLY the tail take_new tokens to K, V for the local sliding window
        const int32_t take_new = std::min<int32_t>(res.n_eh, W);
        const int32_t keep_old = std::min<int32_t>(seq.w_cur, W - take_new);
        res.new_w_cur = keep_old + take_new;

        const int32_t new_off = res.n_eh - take_new;
        ggml_tensor * eh_tail = (new_off == 0)
            ? eh_new
            : ggml_view_2d(ctx, eh_new, D, take_new, eh_new->nb[1], (size_t) new_off * eh_new->nb[1]);
        ggml_tensor * an_tail = build_rms_norm(ctx, eh_tail, blk->attn_norm, tgt_eps);
        ggml_tensor * k_lin   = ggml_mul_mat(ctx, blk->wk, an_tail);
        ggml_tensor * v_lin   = ggml_mul_mat(ctx, blk->wv, an_tail);
        if (params->version >= 3) {
            if (params->lora_qkv_down) {
                ggml_tensor * qkv_d = ggml_mul_mat(ctx, params->lora_qkv_down, an_tail);
                const int64_t r = qkv_d->ne[0] / 3;
                ggml_tensor * kd = ggml_cont(ctx, ggml_view_2d(ctx, qkv_d, r, take_new, qkv_d->nb[1], (size_t) r * sizeof(float)));
                ggml_tensor * vd = ggml_cont(ctx, ggml_view_2d(ctx, qkv_d, r, take_new, qkv_d->nb[1], (size_t) (2 * r) * sizeof(float)));
                k_lin = apply_lora_up_add(ctx, k_lin, kd, params->lora_k_up, 1.0f);
                v_lin = apply_lora_up_add(ctx, v_lin, vd, params->lora_v_up, 1.0f);
            } else {
                k_lin = apply_lora_add(ctx, k_lin, an_tail, params->lora_k_down, params->lora_k_up, 1.0f);
                v_lin = apply_lora_add(ctx, v_lin, an_tail, params->lora_v_down, params->lora_v_up, 1.0f);
            }
        }
        ggml_tensor * k_new = ggml_reshape_3d(ctx, k_lin, hd, nkv, take_new);
        ggml_tensor * v_new = ggml_reshape_3d(ctx, v_lin, hd, nkv, take_new);
        if (blk->attn_k_norm) {
            k_new = build_rms_norm(ctx, k_new, blk->attn_k_norm, tgt_eps);
        }

        const size_t k_nb1 = seq.k_eh_win[res.eh_dst_idx]->nb[1];
        const size_t k_nb2 = seq.k_eh_win[res.eh_dst_idx]->nb[2];
        if (keep_old > 0) {
            const int32_t src_off = seq.w_cur - keep_old;
            ggml_tensor * old_k = ggml_view_3d(ctx, seq.k_eh_win[eh_src_idx], hd, nkv, keep_old, k_nb1, k_nb2, (size_t) src_off * k_nb2);
            ggml_tensor * old_v = ggml_view_3d(ctx, seq.v_eh_win[eh_src_idx], hd, nkv, keep_old, k_nb1, k_nb2, (size_t) src_off * k_nb2);
            res.k_eh_cur = ggml_concat(ctx, old_k, k_new, 2);
            res.v_eh_cur = ggml_concat(ctx, old_v, v_new, 2);
        } else {
            res.k_eh_cur = k_new;
            res.v_eh_cur = v_new;
        }
        ggml_tensor * dst_k = ggml_view_3d(ctx, seq.k_eh_win[res.eh_dst_idx], hd, nkv, res.new_w_cur, k_nb1, k_nb2, 0);
        ggml_tensor * dst_v = ggml_view_3d(ctx, seq.v_eh_win[res.eh_dst_idx], hd, nkv, res.new_w_cur, k_nb1, k_nb2, 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, res.k_eh_cur, dst_k));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, res.v_eh_cur, dst_v));

        // Low-rate hierarchical coarse chunker + encoder (F16 KV cache)
        ggml_tensor * comp_new = ggml_mul_mat(ctx, params->eh_down, build_rms_norm(ctx, eh_new, params->eh_down_norm, eps));
        const int32_t total_p      = seq.p_cur + res.n_eh;
        const int32_t n_new_chunks = total_p / C_enc;
        res.new_p_cur              = total_p % C_enc;

        ggml_tensor * stream = comp_new;
        if (seq.p_cur > 0) {
            ggml_tensor * p_old = ggml_view_2d(ctx, seq.pending[p_src_idx], Dhalf, seq.p_cur, seq.pending[p_src_idx]->nb[1], 0);
            stream = ggml_concat(ctx, p_old, comp_new, 1);
        }

        if (res.new_p_cur > 0) {
            const int32_t rem_off = n_new_chunks * C_enc;
            ggml_tensor * rem_v = ggml_view_2d(ctx, stream, Dhalf, res.new_p_cur, stream->nb[1], (size_t) rem_off * stream->nb[1]);
            ggml_tensor * dst_p = ggml_view_2d(ctx, seq.pending[res.p_dst_idx], Dhalf, res.new_p_cur, seq.pending[res.p_dst_idx]->nb[1], 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, rem_v, dst_p));
        }

        const int32_t m = std::min<int32_t>(n_new_chunks, std::max<int32_t>(0, seq.max_coarse - seq.n_coarse));
        res.m_coarse = m;
        if (m > 0) {
            ggml_tensor * chunk_in = ggml_view_2d(ctx, stream, Dhalf, m * C_enc, stream->nb[1], 0);
            chunk_in = ggml_reshape_2d(ctx, ggml_cont(ctx, chunk_in), (int64_t) C_enc * Dhalf, m);
            ggml_tensor * cur = build_rms_norm(ctx, ggml_mul_mat(ctx, params->chunker_proj, chunk_in), params->chunker_norm, eps);

            res.pos_coarse_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, m);
            ggml_set_input(res.pos_coarse_t);
            res.pos_coarse_host.resize((size_t) m);
            for (int32_t i = 0; i < m; ++i) res.pos_coarse_host[i] = seq.n_coarse + i;

            const int32_t kv_len = seq.n_coarse + m;
            if (m > 1) {
                res.mask_coarse_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv_len, m);
                ggml_set_input(res.mask_coarse_t);
                res.mask_coarse_host.resize((size_t) kv_len * (size_t) m);
                for (int32_t q = 0; q < m; ++q) {
                    for (int32_t k = 0; k < kv_len; ++k) {
                        res.mask_coarse_host[(size_t) q * kv_len + k] = (k <= seq.n_coarse + q) ? 0.0f : -INFINITY;
                    }
                }
            }

            const int32_t c_nh  = params->coarse_heads;
            const int32_t c_nkv = params->coarse_kv_heads;
            const int32_t c_hd  = params->coarse_head_dim;
            for (int32_t l = 0; l < params->n_coarse_layers; ++l) {
                const auto & lw = params->coarse_layers[l];
                ggml_tensor * an = build_rms_norm(ctx, cur, lw.attn_norm, eps);
                ggml_tensor * q  = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wq, an), c_hd, c_nh,  m);
                ggml_tensor * k  = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wk, an), c_hd, c_nkv, m);
                ggml_tensor * v  = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, lw.wv, an), c_hd, c_nkv, m);
                q = build_rms_norm(ctx, q, lw.q_norm, eps);
                k = build_rms_norm(ctx, k, lw.k_norm, eps);
                q = ggml_rope_ext(ctx, q, res.pos_coarse_t, nullptr, c_hd, GGML_ROPE_TYPE_NEOX, 0,
                                  params->coarse_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                k = ggml_rope_ext(ctx, k, res.pos_coarse_t, nullptr, c_hd, GGML_ROPE_TYPE_NEOX, 0,
                                  params->coarse_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

                const size_t c_nb2 = seq.coarse_k[l]->nb[2];
                ggml_tensor * k_dst = ggml_view_3d(ctx, seq.coarse_k[l], c_hd, c_nkv, m, seq.coarse_k[l]->nb[1], c_nb2, (size_t) seq.n_coarse * c_nb2);
                ggml_tensor * v_dst = ggml_view_3d(ctx, seq.coarse_v[l], c_hd, c_nkv, m, seq.coarse_v[l]->nb[1], c_nb2, (size_t) seq.n_coarse * c_nb2);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, k, k_dst));
                ggml_build_forward_expand(gf, ggml_cpy(ctx, v, v_dst));

                ggml_tensor * k_all = ggml_view_3d(ctx, seq.coarse_k[l], c_hd, c_nkv, kv_len, seq.coarse_k[l]->nb[1], c_nb2, 0);
                ggml_tensor * v_all = ggml_view_3d(ctx, seq.coarse_v[l], c_hd, c_nkv, kv_len, seq.coarse_v[l]->nb[1], c_nb2, 0);
                ggml_tensor * attn  = build_gqa_attn(ctx, q, k_all, v_all, res.mask_coarse_t, c_hd, c_nh, m);
                cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, lw.wo, attn));

                ggml_tensor * fn   = build_rms_norm(ctx, cur, lw.ffn_norm, eps);
                ggml_tensor * gate = ggml_silu(ctx, ggml_mul_mat(ctx, lw.w_gate, fn));
                ggml_tensor * up   = ggml_mul_mat(ctx, lw.w_up, fn);
                cur = ggml_add(ctx, cur, ggml_mul_mat(ctx, lw.w_down, ggml_mul(ctx, gate, up)));
            }

            ggml_tensor * x_last = ggml_view_2d(ctx, cur, Dc, 1, cur->nb[1], (size_t) (m - 1) * cur->nb[1]);
            auto kv_u = build_converter_kv_into(ctx, gf, x_last, params, blk, tgt_eps, seq);
            res.k_u_cur = kv_u.first;
            res.v_u_cur = kv_u.second;
        }
    }

    ggml_tensor * f_tail = ggml_view_2d(ctx, f_all, D, 1, f_all->nb[1], (size_t) (n_rows - 1) * f_all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, f_tail, seq.h_last));
    res.h_last_c = f_tail;
    return res;
}

} // namespace

ggml_backend_t llama_dpulse_target_backend(const struct llama_context * ctx_tgt) {
    if (!ctx_tgt) return nullptr;
    const auto & model = ctx_tgt->get_model();
    return pick_dpulse_backend(ctx_tgt, get_target_lm_head(model));
}

bool llama_dpulse_reset(
        struct llama_context       * ctx_tgt,
        const llama_dpulse_params  * params,
        llama_seq_id                 seq_id) {
    if (!ctx_tgt || !params) return false;
    const auto & model = ctx_tgt->get_model();
    const llama_layer * blk = get_target_draft_layer(model, params);
    if (!blk) return false;

    std::lock_guard<std::mutex> lock(g_dpulse_mtx);
    auto & st  = get_or_init_state(ctx_tgt, params);
    auto & seq = get_or_alloc_seq(st, ctx_tgt, params, seq_id);
    get_or_build_output_sub(st, model, params);

    seq.eh_idx = 0;
    seq.p_idx = 0;
    seq.w_cur = 0;
    seq.p_cur = 0;
    seq.n_coarse = 0;
    seq.has_h_last = false;

    ggml_init_params ip = { st.gmem.size(), st.gmem.data(), true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 128, false);

    ggml_tensor * x0 = ggml_reshape_2d(ctx, params->coarse_init, params->d_coarse, 1);
    build_converter_kv_into(ctx, gf, x0, params, blk, model.hparams.f_norm_rms_eps, seq);

    const bool ok = exec_graph(st, gf, []() {});
    ggml_free(ctx);
    return ok;
}

bool llama_dpulse_ingest(
        struct llama_context       * ctx_tgt,
        const llama_dpulse_params  * params,
        llama_seq_id                 seq_id,
        int32_t                      row0,
        int32_t                      n_rows,
        const llama_token          * tokens) {
    if (!ctx_tgt || !params || !tokens || n_rows <= 0) return false;
    ggml_tensor * h_dev     = ctx_tgt->get_h_nextn_dev();
    const float * h_host    = h_dev ? nullptr : llama_get_embeddings_nextn(ctx_tgt);
    ggml_tensor * layer_dev = (params->version >= 3 && params->n_tap_layers > 0) ? ctx_tgt->get_layer_inp_dev() : nullptr;
    if (!h_dev && !h_host) return false;

    const auto & model = ctx_tgt->get_model();
    const llama_layer * blk = get_target_draft_layer(model, params);
    if (!blk) return false;

    if (row0 < 0 || (h_dev && row0 + n_rows > h_dev->ne[1])) return false;

    std::lock_guard<std::mutex> lock(g_dpulse_mtx);
    auto & st  = get_or_init_state(ctx_tgt, params);
    auto & seq = get_or_alloc_seq(st, ctx_tgt, params, seq_id);

    ggml_init_params ip = { st.gmem.size(), st.gmem.data(), true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);

    auto ir = build_ingest_nodes(ctx, gf, ctx_tgt, model, blk, h_dev, h_host, layer_dev, params, seq, row0, n_rows, tokens);

    const bool ok = exec_graph(st, gf, [&]() {
        if (ir.h_host_in_t)    ggml_backend_tensor_set(ir.h_host_in_t,    ir.h_host_src,              0, ir.h_host_nbytes);
        if (ir.tap0_host_in_t) ggml_backend_tensor_set(ir.tap0_host_in_t, ir.tap0_host_src,           0, ir.tap_host_nbytes);
        if (ir.tap1_host_in_t) ggml_backend_tensor_set(ir.tap1_host_in_t, ir.tap1_host_src,           0, ir.tap_host_nbytes);
        if (ir.tok_ids_t)      ggml_backend_tensor_set(ir.tok_ids_t,      ir.tok_ids_host.data(),     0, ir.tok_ids_host.size() * sizeof(int32_t));
        if (ir.pos_coarse_t)   ggml_backend_tensor_set(ir.pos_coarse_t,   ir.pos_coarse_host.data(),  0, ir.pos_coarse_host.size() * sizeof(int32_t));
        if (ir.mask_coarse_t)  ggml_backend_tensor_set(ir.mask_coarse_t,  ir.mask_coarse_host.data(), 0, ir.mask_coarse_host.size() * sizeof(float));
    });

    ggml_free(ctx);

    if (ok) {
        if (ir.n_eh > 0) {
            seq.eh_idx = ir.eh_dst_idx;
            seq.w_cur  = ir.new_w_cur;
            seq.p_idx  = ir.p_dst_idx;
            seq.p_cur  = ir.new_p_cur;
            seq.n_coarse += ir.m_coarse;
        }
        seq.has_h_last = true;
    }
    return ok;
}

int32_t llama_dpulse_step(
        struct llama_context       * ctx_tgt,
        const llama_dpulse_params  * params,
        llama_seq_id                 seq_id,
        int32_t                      ingest_row0,
        int32_t                      ingest_n_rows,
        const llama_token          * ingest_tokens,
        llama_token                  anchor_tok,
        int32_t                      n_draft,
        float                        p_min,
        llama_token                * out_tokens,
        float                      * out_probs) {
    if (!ctx_tgt || !params || !out_tokens || n_draft <= 0) return 0;
    const auto & model = ctx_tgt->get_model();
    const llama_layer * blk = get_target_draft_layer(model, params);
    if (!blk) return 0;

    std::lock_guard<std::mutex> lock(g_dpulse_mtx);
    auto & st = get_or_init_state(ctx_tgt, params);
    auto it = st.seqs.find(seq_id);
    if (it == st.seqs.end()) return 0;
    auto & seq = *it->second;

    const bool do_ingest = (ingest_n_rows > 0 && ingest_tokens != nullptr);
    ggml_tensor * h_dev     = do_ingest ? ctx_tgt->get_h_nextn_dev() : nullptr;
    const float * h_host    = (do_ingest && !h_dev) ? llama_get_embeddings_nextn(ctx_tgt) : nullptr;
    ggml_tensor * layer_dev = (do_ingest && params->version >= 3 && params->n_tap_layers > 0) ? ctx_tgt->get_layer_inp_dev() : nullptr;
    if (do_ingest && ((!h_dev && !h_host) || ingest_row0 < 0 || (h_dev && ingest_row0 + ingest_n_rows > h_dev->ne[1]))) {
        return 0;
    }
    if (!do_ingest && !seq.has_h_last) return 0;

    const int32_t K = std::min<int32_t>(n_draft, params->max_draft_k);
    if (K <= 0) return 0;

    const int32_t D       = params->d_model;
    const int32_t R       = params->prefix_len;
    const int32_t nh      = params->n_heads;
    const int32_t nkv     = params->n_kv_heads;
    const int32_t hd      = params->head_dim;
    const int32_t n_rot   = params->n_rot;
    const float   eps     = params->rms_norm_eps;
    const float   tgt_eps = model.hparams.f_norm_rms_eps;
    const float   theta   = params->target_rope_theta;

    ggml_tensor * lm_head_w   = get_or_build_output_sub(st, model, params);
    ggml_tensor * head_norm_w = (params->version >= 3)
        ? model.output_norm
        : (blk->nextn.shared_head_norm ? blk->nextn.shared_head_norm : model.output_norm);
    const int64_t V_eff       = lm_head_w->ne[1];
    const bool    need_probs  = (p_min > 0.0f) || (out_probs != nullptr);

    ggml_init_params ip = { st.gmem.size(), st.gmem.data(), true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);

    ingest_build_result ir;
    ggml_tensor * k_u_cur  = seq.k_u_prefix;
    ggml_tensor * v_u_cur  = seq.v_u_prefix;
    ggml_tensor * k_eh_cur = nullptr;
    ggml_tensor * v_eh_cur = nullptr;
    ggml_tensor * h_cur    = seq.h_last;
    int32_t       wcur     = seq.w_cur;

    if (do_ingest) {
        ir       = build_ingest_nodes(ctx, gf, ctx_tgt, model, blk, h_dev, h_host, layer_dev, params, seq, ingest_row0, ingest_n_rows, ingest_tokens);
        k_u_cur  = ir.k_u_cur;
        v_u_cur  = ir.v_u_cur;
        k_eh_cur = ir.k_eh_cur;
        v_eh_cur = ir.v_eh_cur;
        h_cur    = ir.h_last_c;
        wcur     = ir.new_w_cur;
    } else if (wcur > 0) {
        k_eh_cur = ggml_view_3d(ctx, seq.k_eh_win[seq.eh_idx], hd, nkv, wcur,
                                seq.k_eh_win[seq.eh_idx]->nb[1], seq.k_eh_win[seq.eh_idx]->nb[2], 0);
        v_eh_cur = ggml_view_3d(ctx, seq.v_eh_win[seq.eh_idx], hd, nkv, wcur,
                                seq.v_eh_win[seq.eh_idx]->nb[1], seq.v_eh_win[seq.eh_idx]->nb[2], 0);
    }

    const int32_t Lctx = R + wcur;

    ggml_tensor * anc_id_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_input(anc_id_t);

    // Zero-projection context KV assembly: k_u_cur is already RoPE'd at [0..R-1]; only RoPE k_eh_cur at [R..R+wcur-1]
    ggml_tensor * k_ctx = k_u_cur;
    ggml_tensor * v_ctx = v_u_cur;
    if (wcur > 0) {
        ggml_tensor * pos_eh = ggml_view_1d(ctx, seq.pos_iota, wcur, (size_t) R * sizeof(int32_t));
        ggml_tensor * k_eh_r = ggml_rope_ext(ctx, k_eh_cur, pos_eh, nullptr, n_rot, GGML_ROPE_TYPE_NEOX, 0,
                                             theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k_ctx = ggml_concat(ctx, k_u_cur, k_eh_r, 2);
        v_ctx = ggml_concat(ctx, v_u_cur, v_eh_cur, 2);
    }

    ggml_tensor * e_cur = ggml_get_rows(ctx, model.tok_embd, anc_id_t);
    ggml_tensor * h_all = nullptr;

    for (int32_t j = 0; j < K; ++j) {
        if (j > 0) {
            ggml_tensor * ln = build_rms_norm(ctx, h_cur, params->lat_in_norm, eps);
            ggml_tensor * se = ggml_view_2d(ctx, params->lat_slot_emb, D, 1, params->lat_slot_emb->nb[1], (size_t) j * params->lat_slot_emb->nb[1]);
            ggml_tensor * lx = ggml_add(ctx, ln, se);
            ggml_tensor * lact = params->lat_gu
                ? ggml_swiglu(ctx, ggml_mul_mat(ctx, params->lat_gu, lx))
                : ggml_swiglu_split(ctx, ggml_mul_mat(ctx, params->lat_gate, lx), ggml_mul_mat(ctx, params->lat_up, lx));
            e_cur = ggml_mul_mat(ctx, params->lat_down, lact);
        }

        ggml_tensor * eh_j = build_fuse_eh(ctx, e_cur, h_cur, blk, params, tgt_eps);
        ggml_tensor * sb   = ggml_view_2d(ctx, params->eh_slot_bias, D, 1, params->eh_slot_bias->nb[1], (size_t) j * params->eh_slot_bias->nb[1]);
        ggml_tensor * x_q  = ggml_add(ctx, eh_j, sb);

        const float g = params->lora_slot_gate_host ? params->lora_slot_gate_host[j] : 1.0f;
        ggml_tensor * an = build_rms_norm(ctx, x_q, blk->attn_norm, tgt_eps);

        ggml_tensor * q_full = ggml_mul_mat(ctx, blk->wq, an);
        ggml_tensor * k_cur  = ggml_mul_mat(ctx, blk->wk, an);
        ggml_tensor * v_cur  = ggml_mul_mat(ctx, blk->wv, an);
        if (std::fabs(g) >= 1e-6f) {
            if (params->lora_qkv_down) {
                ggml_tensor * qkv_d = ggml_mul_mat(ctx, params->lora_qkv_down, an);
                const int64_t r = qkv_d->ne[0] / 3;
                ggml_tensor * qd = ggml_view_2d(ctx, qkv_d, r, 1, qkv_d->nb[1], 0);
                ggml_tensor * kd = ggml_view_2d(ctx, qkv_d, r, 1, qkv_d->nb[1], (size_t) r * sizeof(float));
                ggml_tensor * vd = ggml_view_2d(ctx, qkv_d, r, 1, qkv_d->nb[1], (size_t) (2 * r) * sizeof(float));
                q_full = apply_lora_up_add(ctx, q_full, qd, params->lora_q_up, g);
                k_cur  = apply_lora_up_add(ctx, k_cur,  kd, params->lora_k_up, g);
                v_cur  = apply_lora_up_add(ctx, v_cur,  vd, params->lora_v_up, g);
            } else {
                q_full = apply_lora_add(ctx, q_full, an, params->lora_q_down, params->lora_q_up, g);
                k_cur  = apply_lora_add(ctx, k_cur,  an, params->lora_k_down, params->lora_k_up, g);
                v_cur  = apply_lora_add(ctx, v_cur,  an, params->lora_v_down, params->lora_v_up, g);
            }
        }

        const bool has_q_gate = (blk->wq && blk->wq->ne[1] == (int64_t) hd * nh * 2);
        ggml_tensor * q    = nullptr;
        ggml_tensor * gate = nullptr;
        if (has_q_gate) {
            q = ggml_view_3d(ctx, q_full, hd, nh, 1,
                             sizeof(float) * (size_t) hd * 2,
                             sizeof(float) * (size_t) hd * 2 * (size_t) nh, 0);
            q = ggml_cont(ctx, q);
            gate = ggml_view_3d(ctx, q_full, hd, nh, 1,
                                sizeof(float) * (size_t) hd * 2,
                                sizeof(float) * (size_t) hd * 2 * (size_t) nh,
                                sizeof(float) * (size_t) hd);
            gate = ggml_cont_2d(ctx, gate, (int64_t) hd * nh, 1);
        } else {
            q = ggml_reshape_3d(ctx, q_full, hd, nh, 1);
        }
        if (blk->attn_q_norm) {
            q = build_rms_norm(ctx, q, blk->attn_q_norm, tgt_eps);
        }

        k_cur = ggml_reshape_3d(ctx, k_cur, hd, nkv, 1);
        if (blk->attn_k_norm) {
            k_cur = build_rms_norm(ctx, k_cur, blk->attn_k_norm, tgt_eps);
        }
        v_cur = ggml_reshape_3d(ctx, v_cur, hd, nkv, 1);

        ggml_tensor * pos_q = ggml_view_1d(ctx, seq.pos_iota, 1, (size_t) (Lctx + j) * sizeof(int32_t));
        q     = ggml_rope_ext(ctx, q,     pos_q, nullptr, n_rot, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k_cur = ggml_rope_ext(ctx, k_cur, pos_q, nullptr, n_rot, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

        k_ctx = ggml_concat(ctx, k_ctx, k_cur, 2);
        v_ctx = ggml_concat(ctx, v_ctx, v_cur, 2);

        ggml_tensor * mask_j = (wcur == params->local_win && j < (int32_t) seq.mask_steady.size())
            ? seq.mask_steady[j]
            : ggml_cont(ctx, ggml_view_3d(ctx, seq.mask_full, Lctx + j + 1, 1, nh,
                                          seq.mask_full->nb[1], seq.mask_full->nb[2], 0));
        ggml_tensor * attn   = build_gqa_attn(ctx, q, k_ctx, v_ctx, mask_j, hd, nh, 1);
        if (gate) {
            attn = ggml_mul(ctx, attn, ggml_sigmoid(ctx, gate));
        }
        ggml_tensor * o_out = apply_lora_add(ctx, ggml_mul_mat(ctx, blk->wo, attn), attn, params->lora_o_down, params->lora_o_up, g);
        ggml_tensor * h     = ggml_add(ctx, x_q, o_out);

        ggml_tensor * fn  = build_rms_norm(ctx, h, blk->attn_post_norm, tgt_eps);
        if (params->ffn_ad_down && (params->ffn_ad_gu || (params->ffn_ad_gate && params->ffn_ad_up))) {
            ggml_tensor * fg     = ggml_mul_mat(ctx, blk->ffn_gate, fn);
            ggml_tensor * fu     = ggml_mul_mat(ctx, blk->ffn_up,   fn);
            ggml_tensor * fd     = ggml_mul_mat(ctx, blk->ffn_down, ggml_swiglu_split(ctx, fg, fu));
            ggml_tensor * ad_act = params->ffn_ad_gu
                ? ggml_swiglu(ctx, ggml_mul_mat(ctx, params->ffn_ad_gu, fn))
                : ggml_swiglu_split(ctx, ggml_mul_mat(ctx, params->ffn_ad_gate, fn), ggml_mul_mat(ctx, params->ffn_ad_up, fn));
            ggml_tensor * fd_ad  = ggml_mul_mat(ctx, params->ffn_ad_down, ad_act);
            h = ggml_add(ctx, ggml_add(ctx, h, fd), fd_ad);
        } else {
            ggml_tensor * fg  = apply_lora_add(ctx, ggml_mul_mat(ctx, blk->ffn_gate, fn), fn, params->lora_gate_down, params->lora_gate_up, g);
            ggml_tensor * fu  = apply_lora_add(ctx, ggml_mul_mat(ctx, blk->ffn_up,   fn), fn, params->lora_up_down,   params->lora_up_up,   g);
            ggml_tensor * act = ggml_mul(ctx, ggml_silu(ctx, fg), fu);
            ggml_tensor * fd  = apply_lora_add(ctx, ggml_mul_mat(ctx, blk->ffn_down, act), act, params->lora_down_down, params->lora_down_up, g);
            h = ggml_add(ctx, h, fd);
        }

        ggml_tensor * h_out = build_rms_norm(ctx, h, head_norm_w, tgt_eps);
        h_all = (h_all == nullptr) ? h_out : ggml_concat(ctx, h_all, h_out, 1);
        h_cur = h_out;
    }

    // Single batched lm_head projection + backend argmax for all K draft slots simultaneously
    ggml_tensor * logits = ggml_mul_mat(ctx, lm_head_w, h_all);
    ggml_tensor * argmax = ggml_argmax(ctx, logits);
    ggml_set_output(argmax);
    ggml_build_forward_expand(gf, argmax);

    std::vector<ggml_tensor *> prob_nodes;
    if (need_probs) {
        ggml_tensor * probs = ggml_soft_max(ctx, logits);
        prob_nodes.resize((size_t) K);
        for (int32_t j = 0; j < K; ++j) {
            ggml_tensor * col = ggml_view_2d(ctx, probs, 1, V_eff, sizeof(float), (size_t) j * (size_t) V_eff * sizeof(float));
            ggml_tensor * idx = ggml_view_1d(ctx, argmax, 1, (size_t) j * sizeof(int32_t));
            prob_nodes[j] = ggml_get_rows(ctx, col, idx);
            ggml_set_output(prob_nodes[j]);
            ggml_build_forward_expand(gf, prob_nodes[j]);
        }
    }

    const int32_t anc_i32 = (int32_t) anchor_tok;
    const bool ok = exec_graph(st, gf, [&]() {
        if (do_ingest) {
            if (ir.h_host_in_t)    ggml_backend_tensor_set(ir.h_host_in_t,    ir.h_host_src,              0, ir.h_host_nbytes);
            if (ir.tap0_host_in_t) ggml_backend_tensor_set(ir.tap0_host_in_t, ir.tap0_host_src,           0, ir.tap_host_nbytes);
            if (ir.tap1_host_in_t) ggml_backend_tensor_set(ir.tap1_host_in_t, ir.tap1_host_src,           0, ir.tap_host_nbytes);
            if (ir.tok_ids_t)      ggml_backend_tensor_set(ir.tok_ids_t,      ir.tok_ids_host.data(),     0, ir.tok_ids_host.size() * sizeof(int32_t));
            if (ir.pos_coarse_t)   ggml_backend_tensor_set(ir.pos_coarse_t,   ir.pos_coarse_host.data(),  0, ir.pos_coarse_host.size() * sizeof(int32_t));
            if (ir.mask_coarse_t)  ggml_backend_tensor_set(ir.mask_coarse_t,  ir.mask_coarse_host.data(), 0, ir.mask_coarse_host.size() * sizeof(float));
        }
        ggml_backend_tensor_set(anc_id_t, &anc_i32, 0, sizeof(int32_t));
    });

    int32_t n_emit = 0;
    if (ok) {
        if (do_ingest) {
            if (ir.n_eh > 0) {
                seq.eh_idx = ir.eh_dst_idx;
                seq.w_cur  = ir.new_w_cur;
                seq.p_idx  = ir.p_dst_idx;
                seq.p_cur  = ir.new_p_cur;
                seq.n_coarse += ir.m_coarse;
            }
            seq.has_h_last = true;
        }
        std::vector<int32_t> ids(K, 0);
        ggml_backend_tensor_get(argmax, ids.data(), 0, (size_t) K * sizeof(int32_t));
        std::vector<float> ps(K, 1.0f);
        if (need_probs) {
            for (int32_t j = 0; j < K; ++j) {
                ggml_backend_tensor_get(prob_nodes[j], &ps[j], 0, sizeof(float));
            }
        }
        for (int32_t j = 0; j < K; ++j) {
            if (p_min > 0.0f && ps[j] < p_min) break;
            int32_t tok = ids[j];
            if (params->d2t_host && params->d2t_size > 0 && tok >= 0 && tok < params->d2t_size) {
                tok = params->d2t_host[tok];
            }
            out_tokens[n_emit] = (llama_token) tok;
            if (out_probs) out_probs[n_emit] = ps[j];
            n_emit++;
        }
    }

    ggml_free(ctx);
    return n_emit;
}

int32_t llama_dpulse_draft(
        struct llama_context       * ctx_tgt,
        const llama_dpulse_params  * params,
        llama_seq_id                 seq_id,
        llama_token                  anchor_tok,
        int32_t                      n_draft,
        float                        p_min,
        llama_token                * out_tokens,
        float                      * out_probs) {
    return llama_dpulse_step(ctx_tgt, params, seq_id, 0, 0, nullptr, anchor_tok, n_draft, p_min, out_tokens, out_probs);
}

bool llama_dpulse_warmup(
        struct llama_context       * ctx_tgt,
        const llama_dpulse_params  * params,
        int32_t                      n_draft) {
    if (!ctx_tgt || !params || n_draft <= 0) return false;
    {
        std::lock_guard<std::mutex> lock(g_dpulse_mtx);
        auto & st = get_or_init_state(ctx_tgt, params);
        auto & seq = get_or_alloc_seq(st, ctx_tgt, params, 0);
        seq.w_cur = std::min<int32_t>(4, params->local_win);
        seq.has_h_last = true;
    }
    std::vector<llama_token> dummy_toks((size_t) std::min<int32_t>(n_draft, params->max_draft_k), 0);
    llama_dpulse_draft(ctx_tgt, params, 0, 0, n_draft, 0.0f, dummy_toks.data(), nullptr);
    return llama_dpulse_reset(ctx_tgt, params, 0);
}

void llama_dpulse_free(struct llama_context * ctx_tgt) {
    if (!ctx_tgt) return;
    std::lock_guard<std::mutex> lock(g_dpulse_mtx);
    g_dpulse_states.erase(ctx_tgt);
}
