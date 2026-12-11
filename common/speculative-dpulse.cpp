#include "speculative-dpulse.h"

#include <cstdio>
#include <cstring>
#include <fstream>

namespace {

static int32_t kv_i32(const gguf_context * ctx, const char * key, int32_t def) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def;
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(ctx, id);
        case GGUF_TYPE_UINT32: return (int32_t) gguf_get_val_u32(ctx, id);
        case GGUF_TYPE_INT64:  return (int32_t) gguf_get_val_i64(ctx, id);
        case GGUF_TYPE_UINT64: return (int32_t) gguf_get_val_u64(ctx, id);
        default: return def;
    }
}

static float kv_f32(const gguf_context * ctx, const char * key, float def) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def;
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(ctx, id);
    if (gguf_get_kv_type(ctx, id) == GGUF_TYPE_FLOAT64) return (float) gguf_get_val_f64(ctx, id);
    return def;
}

static std::string kv_str(const gguf_context * ctx, const char * key, const char * def) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) return def;
    const char * s = gguf_get_val_str(ctx, id);
    return s ? std::string(s) : std::string(def);
}

static ggml_tensor * req_tensor(ggml_context * ctx, const std::string & name, std::string * err) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t && err) {
        *err = "missing required DPulse tensor: " + name;
    }
    return t;
}

} // namespace

bool dpulse_is_gguf_adapter(const std::string & path) {
    if (path.empty()) return false;
    gguf_init_params p = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context * ctx = gguf_init_from_file(path.c_str(), p);
    if (!ctx) return false;
    const std::string arch = kv_str(ctx, "general.architecture", "");
    gguf_free(ctx);
    return arch == "dpulse";
}

dpulse_gguf_model * dpulse_gguf_load(const std::string & path, ggml_backend_t backend, std::string * err) {
    ggml_context * ctx_meta = nullptr;
    gguf_init_params params = { /*no_alloc =*/ true, /*ctx =*/ &ctx_meta };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), params);
    if (!gctx || !ctx_meta) {
        if (err) *err = "failed to open GGUF file: " + path;
        if (gctx) gguf_free(gctx);
        if (ctx_meta) ggml_free(ctx_meta);
        return nullptr;
    }

    const std::string arch = kv_str(gctx, "general.architecture", "");
    if (arch != "dpulse") {
        if (err) *err = "GGUF architecture is '" + arch + "', expected 'dpulse'";
        gguf_free(gctx);
        ggml_free(ctx_meta);
        return nullptr;
    }

    auto * m = new dpulse_gguf_model();
    m->gguf_ctx = gctx;
    m->ctx_data = ctx_meta;

    auto & hp = m->hparams;
    hp.version           = kv_i32(gctx, "dpulse.version", 3);
    hp.target_model      = kv_str(gctx, "dpulse.target_model", "Qwen3.5-9B");
    hp.target_layer_idx  = kv_i32(gctx, "dpulse.target_layer_idx", 31);
    hp.n_tap_layers      = kv_i32(gctx, "dpulse.n_tap_layers", 2);
    for (int32_t i = 0; i < 4; ++i) {
        hp.tap_layers[i] = kv_i32(gctx, ("dpulse.tap_layer_" + std::to_string(i)).c_str(), -1);
    }
    hp.d_model           = kv_i32(gctx, "dpulse.d_model", 4096);
    hp.d_fuse            = kv_i32(gctx, "dpulse.d_fuse", 512);
    hp.n_heads           = kv_i32(gctx, "dpulse.n_heads", 16);
    hp.n_kv_heads        = kv_i32(gctx, "dpulse.n_kv_heads", 4);
    hp.head_dim          = kv_i32(gctx, "dpulse.head_dim", 256);
    hp.ff_dim            = kv_i32(gctx, "dpulse.ff_dim", 12288);
    hp.n_rot             = kv_i32(gctx, "dpulse.n_rot", 64);
    hp.target_rope_theta = kv_f32(gctx, "dpulse.target_rope_theta", 10000000.0f);
    hp.d_coarse          = kv_i32(gctx, "dpulse.d_coarse", 512);
    hp.coarse_heads      = kv_i32(gctx, "dpulse.coarse_heads", 8);
    hp.coarse_kv_heads   = kv_i32(gctx, "dpulse.coarse_kv_heads", 2);
    hp.coarse_head_dim   = kv_i32(gctx, "dpulse.coarse_head_dim", 64);
    hp.coarse_ff_dim     = kv_i32(gctx, "dpulse.coarse_ff_dim", 1024);
    hp.n_coarse_layers   = kv_i32(gctx, "dpulse.n_coarse_layers", 1);
    hp.chunk_size_enc    = kv_i32(gctx, "dpulse.chunk_size_enc", 4);
    hp.prefix_len        = kv_i32(gctx, "dpulse.prefix_len", 4);
    hp.local_win         = kv_i32(gctx, "dpulse.local_win", 64);
    hp.coarse_rope_theta = kv_f32(gctx, "dpulse.coarse_rope_theta", 10000.0f);
    hp.max_draft_k       = kv_i32(gctx, "dpulse.max_draft_k", 4);
    hp.latent_ff_dim     = kv_i32(gctx, "dpulse.latent_ff_dim", 1536);
    hp.lora_r_lat        = kv_i32(gctx, "dpulse.lora_r_lat", 128);
    hp.lora_alpha        = kv_f32(gctx, "dpulse.lora_alpha", 128.0f);
    hp.rms_norm_eps      = kv_f32(gctx, "dpulse.rms_norm_eps", 1e-6f);

    if (backend != nullptr) {
        m->backend = backend;
        m->owns_backend = false;
    } else {
        m->backend = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
        m->owns_backend = true;
    }

    m->buf = ggml_backend_alloc_ctx_tensors(m->ctx_data, m->backend);
    if (!m->buf) {
        if (err) *err = "failed to allocate backend buffer for DPulse weights";
        dpulse_gguf_free(m);
        return nullptr;
    }

    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        if (err) *err = "failed to reopen GGUF file: " + path;
        dpulse_gguf_free(m);
        return nullptr;
    }

    const size_t data_offset = gguf_get_data_offset(gctx);
    const int64_t n_tensors  = gguf_get_n_tensors(gctx);
    std::vector<uint8_t> staging;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t = ggml_get_tensor(m->ctx_data, name);
        if (!t) continue;
        const size_t nbytes = ggml_nbytes(t);
        const size_t offs   = data_offset + gguf_get_tensor_offset(gctx, i);
        if (staging.size() < nbytes) staging.resize(nbytes);
        fin.seekg((std::streamoff) offs, std::ios::beg);
        fin.read((char *) staging.data(), (std::streamsize) nbytes);
        if (!fin) {
            if (err) *err = std::string("short read for DPulse tensor: ") + name;
            dpulse_gguf_free(m);
            return nullptr;
        }
        ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
        if (std::strcmp(name, "dpulse.d2t") == 0 && t->type == GGML_TYPE_I32) {
            m->d2t_host.resize((size_t) t->ne[0]);
            std::memcpy(m->d2t_host.data(), staging.data(), nbytes);
        } else if (std::strcmp(name, "dpulse.coarse_attn_bias") == 0 && t->type == GGML_TYPE_F32) {
            m->coarse_attn_bias_host.resize((size_t) t->ne[0]);
            std::memcpy(m->coarse_attn_bias_host.data(), staging.data(), nbytes);
        } else if (std::strcmp(name, "dpulse.lora.slot_gate") == 0 && t->type == GGML_TYPE_F32) {
            m->lora_slot_gate_host.resize((size_t) t->ne[0]);
            std::memcpy(m->lora_slot_gate_host.data(), staging.data(), nbytes);
        }
    }

    if (hp.version >= 3) {
        m->fh_norm_0   = req_tensor(m->ctx_data, "dpulse.fh.norm_0.weight", err);
        m->fh_norm_1   = req_tensor(m->ctx_data, "dpulse.fh.norm_1.weight", err);
        m->fh_norm_h   = req_tensor(m->ctx_data, "dpulse.fh.norm_h.weight", err);
        m->fh_norm_res = req_tensor(m->ctx_data, "dpulse.fh.norm_res.weight", err);
        m->fh_w0       = req_tensor(m->ctx_data, "dpulse.fh.w0.weight", err);
        m->fh_w1       = req_tensor(m->ctx_data, "dpulse.fh.w1.weight", err);
        m->fh_wh       = req_tensor(m->ctx_data, "dpulse.fh.wh.weight", err);
        m->fh_up       = req_tensor(m->ctx_data, "dpulse.fh.up.weight", err);

        m->eh_enorm    = req_tensor(m->ctx_data, "dpulse.eh.enorm.weight", err);
        m->eh_hnorm    = req_tensor(m->ctx_data, "dpulse.eh.hnorm.weight", err);
        m->eh_proj     = req_tensor(m->ctx_data, "dpulse.eh.proj.weight", err);
        m->eh_skip_e   = req_tensor(m->ctx_data, "dpulse.eh.skip_e", err);
        m->eh_skip_h   = req_tensor(m->ctx_data, "dpulse.eh.skip_h", err);
        m->eh_ff_norm  = ggml_get_tensor(m->ctx_data, "dpulse.eh.ff_norm.weight");
        m->eh_ff_gate  = ggml_get_tensor(m->ctx_data, "dpulse.eh.ff_gate.weight");
        m->eh_ff_up    = ggml_get_tensor(m->ctx_data, "dpulse.eh.ff_up.weight");
        m->eh_ff_gu    = ggml_get_tensor(m->ctx_data, "dpulse.eh.ff_gu.weight");
        m->eh_ff_down  = ggml_get_tensor(m->ctx_data, "dpulse.eh.ff_down.weight");

        if (!m->fh_norm_0 || !m->fh_norm_1 || !m->fh_norm_h || !m->fh_norm_res ||
            !m->fh_w0 || !m->fh_w1 || !m->fh_wh || !m->fh_up ||
            !m->eh_enorm || !m->eh_hnorm || !m->eh_proj || !m->eh_skip_e || !m->eh_skip_h) {
            dpulse_gguf_free(m);
            return nullptr;
        }
    }

    m->eh_down_norm     = req_tensor(m->ctx_data, "dpulse.eh_down_norm.weight", err);
    m->eh_down          = req_tensor(m->ctx_data, "dpulse.eh_down.weight", err);
    m->chunker_proj     = req_tensor(m->ctx_data, "dpulse.chunker.proj.weight", err);
    m->chunker_norm     = req_tensor(m->ctx_data, "dpulse.chunker.norm.weight", err);
    m->coarse_init      = req_tensor(m->ctx_data, "dpulse.coarse_init", err);
    m->conv_in_norm     = req_tensor(m->ctx_data, "dpulse.conv.in_norm.weight", err);
    m->conv_proj        = req_tensor(m->ctx_data, "dpulse.conv.proj.weight", err);
    m->conv_out_norm    = req_tensor(m->ctx_data, "dpulse.conv.out_norm.weight", err);
    m->coarse_attn_bias = req_tensor(m->ctx_data, "dpulse.coarse_attn_bias", err);
    m->lat_in_norm      = req_tensor(m->ctx_data, "dpulse.lat.in_norm.weight", err);
    m->lat_gu           = ggml_get_tensor(m->ctx_data, "dpulse.lat.gu.weight");
    if (!m->lat_gu) {
        m->lat_gate     = req_tensor(m->ctx_data, "dpulse.lat.gate.weight", err);
        m->lat_up       = req_tensor(m->ctx_data, "dpulse.lat.up.weight", err);
    }
    m->lat_down         = req_tensor(m->ctx_data, "dpulse.lat.down.weight", err);
    m->lat_slot_emb     = req_tensor(m->ctx_data, "dpulse.lat.slot_emb.weight", err);
    m->eh_slot_bias     = req_tensor(m->ctx_data, "dpulse.eh_slot_bias", err);
    m->lora_qkv_down    = ggml_get_tensor(m->ctx_data, "dpulse.lora.qkv.down.weight");
    if (!m->lora_qkv_down) {
        m->lora_q_down  = req_tensor(m->ctx_data, "dpulse.lora.q.down.weight", err);
        m->lora_k_down  = req_tensor(m->ctx_data, "dpulse.lora.k.down.weight", err);
        m->lora_v_down  = req_tensor(m->ctx_data, "dpulse.lora.v.down.weight", err);
    }
    m->lora_q_up        = req_tensor(m->ctx_data, "dpulse.lora.q.up.weight", err);
    m->lora_k_up        = req_tensor(m->ctx_data, "dpulse.lora.k.up.weight", err);
    m->lora_v_up        = req_tensor(m->ctx_data, "dpulse.lora.v.up.weight", err);
    m->lora_o_down      = req_tensor(m->ctx_data, "dpulse.lora.o.down.weight", err);
    m->lora_o_up        = req_tensor(m->ctx_data, "dpulse.lora.o.up.weight", err);
    m->lora_slot_gate   = req_tensor(m->ctx_data, "dpulse.lora.slot_gate", err);

    m->ffn_ad_gu        = ggml_get_tensor(m->ctx_data, "dpulse.ffn_ad.gu.weight");
    m->ffn_ad_gate      = ggml_get_tensor(m->ctx_data, "dpulse.ffn_ad.gate.weight");
    m->ffn_ad_up        = ggml_get_tensor(m->ctx_data, "dpulse.ffn_ad.up.weight");
    m->ffn_ad_down      = ggml_get_tensor(m->ctx_data, "dpulse.ffn_ad.down.weight");
    const bool has_ffn_ad = (m->ffn_ad_down && (m->ffn_ad_gu || (m->ffn_ad_gate && m->ffn_ad_up)));
    if (!has_ffn_ad) {
        m->lora_gate_down   = req_tensor(m->ctx_data, "dpulse.lora.gate.down.weight", err);
        m->lora_gate_up     = req_tensor(m->ctx_data, "dpulse.lora.gate.up.weight", err);
        m->lora_up_down     = req_tensor(m->ctx_data, "dpulse.lora.up.down.weight", err);
        m->lora_up_up       = req_tensor(m->ctx_data, "dpulse.lora.up.up.weight", err);
        m->lora_down_down   = req_tensor(m->ctx_data, "dpulse.lora.down.down.weight", err);
        m->lora_down_up     = req_tensor(m->ctx_data, "dpulse.lora.down.up.weight", err);
    }
    m->d2t              = ggml_get_tensor(m->ctx_data, "dpulse.d2t");

    const bool has_lat = (m->lat_gu || (m->lat_gate && m->lat_up));
    const bool has_qkv_down = (m->lora_qkv_down || (m->lora_q_down && m->lora_k_down && m->lora_v_down));
    if (!m->eh_down_norm || !m->eh_down || !m->chunker_proj || !m->chunker_norm || !m->coarse_init ||
        !m->conv_in_norm || !m->conv_proj || !m->conv_out_norm || !m->coarse_attn_bias ||
        !m->lat_in_norm || !has_lat || !m->lat_down || !m->lat_slot_emb || !m->eh_slot_bias ||
        !has_qkv_down || !m->lora_q_up || !m->lora_k_up || !m->lora_v_up ||
        !m->lora_o_down || !m->lora_o_up || !m->lora_slot_gate ||
        (!has_ffn_ad && (!m->lora_gate_down || !m->lora_gate_up || !m->lora_up_down || !m->lora_up_up ||
                         !m->lora_down_down || !m->lora_down_up))) {
        dpulse_gguf_free(m);
        return nullptr;
    }

    m->coarse_layers.resize((size_t) hp.n_coarse_layers);
    for (int32_t l = 0; l < hp.n_coarse_layers; ++l) {
        const std::string p = "dpulse.coarse." + std::to_string(l) + ".";
        auto & lw = m->coarse_layers[(size_t) l];
        lw.attn_norm = req_tensor(m->ctx_data, p + "attn_norm.weight", err);
        lw.wq        = req_tensor(m->ctx_data, p + "wq.weight", err);
        lw.wk        = req_tensor(m->ctx_data, p + "wk.weight", err);
        lw.wv        = req_tensor(m->ctx_data, p + "wv.weight", err);
        lw.wo        = req_tensor(m->ctx_data, p + "wo.weight", err);
        lw.q_norm    = req_tensor(m->ctx_data, p + "q_norm.weight", err);
        lw.k_norm    = req_tensor(m->ctx_data, p + "k_norm.weight", err);
        lw.ffn_norm  = req_tensor(m->ctx_data, p + "ffn_norm.weight", err);
        lw.w_gate    = req_tensor(m->ctx_data, p + "w_gate.weight", err);
        lw.w_up      = req_tensor(m->ctx_data, p + "w_up.weight", err);
        lw.w_down    = req_tensor(m->ctx_data, p + "w_down.weight", err);
        if (!lw.attn_norm || !lw.wq || !lw.wk || !lw.wv || !lw.wo ||
            !lw.q_norm || !lw.k_norm || !lw.ffn_norm || !lw.w_gate || !lw.w_up || !lw.w_down) {
            dpulse_gguf_free(m);
            return nullptr;
        }
    }

    return m;
}

void dpulse_gguf_free(dpulse_gguf_model * model) {
    if (!model) return;
    if (model->buf) { ggml_backend_buffer_free(model->buf); model->buf = nullptr; }
    if (model->ctx_data) { ggml_free(model->ctx_data); model->ctx_data = nullptr; }
    if (model->gguf_ctx) { gguf_free(model->gguf_ctx); model->gguf_ctx = nullptr; }
    if (model->owns_backend && model->backend) { ggml_backend_free(model->backend); model->backend = nullptr; }
    delete model;
}
