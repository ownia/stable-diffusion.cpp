#ifndef __SD_MODEL_DIFFUSION_DREAMLITE_HPP__
#define __SD_MODEL_DIFFUSION_DREAMLITE_HPP__

#include <vector>

#include "model.h"
#include "model/common/block.hpp"
#include "model/diffusion/model.hpp"

/*============================================ DreamLite UNet ============================================*/
// DreamLite-base / DreamLite-mobile UNet (diffusers `DreamLiteUNetModel`).
// SDXL-like UNet2DConditionModel with:
//   * depthwise-separable resnet convolutions (`use_sep_conv`)
//   * Grouped-Query cross/self attention with per-head RMS qk-norm (`num_kv_heads = 1`)
//   * `addition_embed_type == "time"` (time_ids = [width, height])
//   * `encoder_hid_dim_type == "text_proj_rms"` (Linear(2048->2304) + RMSNorm)
// Weights use the diffusers naming convention under the `model.diffusion_model.` prefix.

#define DREAMLITE_GRAPH_SIZE 102400

struct DreamLiteUNetConfig {
    SDVersion version                   = VERSION_DREAMLITE;
    int in_channels                     = 4;
    int out_channels                    = 4;
    std::vector<int> block_out_channels = {256, 512, 896};
    std::vector<int> attention_heads    = {4, 8, 14};  // num_attention_heads per block
    std::vector<int> transformer_layers = {1, 2, 4};   // transformer_layers_per_block
    std::vector<bool> down_self_attn    = {false, false, true};
    int layers_per_block                = 2;
    int attention_head_dim              = 64;  // block_out / num_heads
    int num_kv_heads                    = 1;
    int cross_attention_dim             = 2304;
    int encoder_hid_dim                 = 2048;
    int time_embed_dim                  = 1024;  // block_out[0] * 4
    int addition_time_embed_dim         = 256;
    int projection_class_emb_dim        = 512;  // 2 * addition_time_embed_dim
    int norm_num_groups                 = 32;
    float norm_eps                      = 1e-5f;
    int ff_mult                         = 3;
};

// Depthwise convolution (groups == channels). Kernel stored as [kw, kh, 1, channels].
class DreamLiteDepthwiseConv2d : public UnaryBlock {
protected:
    int64_t channels;
    std::pair<int, int> kernel_size;
    std::pair<int, int> stride;
    std::pair<int, int> padding;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map, const std::string prefix = "") override {
        params["weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kernel_size.second, kernel_size.first, 1, channels);
    }

public:
    DreamLiteDepthwiseConv2d(int64_t channels,
                             std::pair<int, int> kernel_size = {3, 3},
                             std::pair<int, int> stride      = {1, 1},
                             std::pair<int, int> padding     = {1, 1})
        : channels(channels),
          kernel_size(kernel_size),
          stride(stride),
          padding(padding) {}

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        ggml_tensor* w = params["weight"];
        if (ctx->conv2d_direct_enabled) {
            return ggml_conv_2d_dw_direct(ctx->ggml_ctx, w, x, stride.second, stride.first, padding.second, padding.first, 1, 1);
        }
        return ggml_conv_2d_dw(ctx->ggml_ctx, w, x, stride.second, stride.first, padding.second, padding.first, 1, 1);
    }
};

// Depthwise-separable convolution: depthwise(in) -> pointwise(in -> out), both without bias.
class DreamLiteSepConv2d : public UnaryBlock {
public:
    DreamLiteSepConv2d(int64_t in_channels, int64_t out_channels) {
        blocks["depthwise"] = std::shared_ptr<GGMLBlock>(new DreamLiteDepthwiseConv2d(in_channels, {3, 3}, {1, 1}, {1, 1}));
        blocks["pointwise"] = std::shared_ptr<GGMLBlock>(new Conv2d(in_channels, out_channels, {1, 1}, {1, 1}, {0, 0}, {1, 1}, false));
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        auto depthwise = std::dynamic_pointer_cast<DreamLiteDepthwiseConv2d>(blocks["depthwise"]);
        auto pointwise = std::dynamic_pointer_cast<Conv2d>(blocks["pointwise"]);
        x              = depthwise->forward(ctx, x);
        x              = pointwise->forward(ctx, x);
        return x;
    }
};

// ResnetBlock2D with depthwise-separable convolutions.
class DreamLiteResnetBlock : public GGMLBlock {
protected:
    int64_t in_channels;
    int64_t out_channels;
    bool has_shortcut;
    int num_groups;
    float eps;

public:
    DreamLiteResnetBlock(int64_t in_channels, int64_t out_channels, int64_t temb_dim, int num_groups, float eps)
        : in_channels(in_channels), out_channels(out_channels), num_groups(num_groups), eps(eps) {
        int64_t mid = out_channels * 2;
        blocks["norm1"]         = std::shared_ptr<GGMLBlock>(new GroupNorm(num_groups, in_channels, eps));
        blocks["conv1"]         = std::shared_ptr<GGMLBlock>(new DreamLiteSepConv2d(in_channels, mid));
        blocks["time_emb_proj"] = std::shared_ptr<GGMLBlock>(new Linear(temb_dim, mid));
        blocks["norm2"]         = std::shared_ptr<GGMLBlock>(new GroupNorm(num_groups, mid, eps));
        blocks["conv2"]         = std::shared_ptr<GGMLBlock>(new DreamLiteSepConv2d(mid, out_channels));
        has_shortcut            = in_channels != out_channels;
        if (has_shortcut) {
            blocks["conv_shortcut"] = std::shared_ptr<GGMLBlock>(new Conv2d(in_channels, out_channels, {1, 1}, {1, 1}, {0, 0}, {1, 1}, true));
        }
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* temb) {
        auto norm1         = std::dynamic_pointer_cast<GroupNorm>(blocks["norm1"]);
        auto conv1         = std::dynamic_pointer_cast<DreamLiteSepConv2d>(blocks["conv1"]);
        auto time_emb_proj = std::dynamic_pointer_cast<Linear>(blocks["time_emb_proj"]);
        auto norm2         = std::dynamic_pointer_cast<GroupNorm>(blocks["norm2"]);
        auto conv2         = std::dynamic_pointer_cast<DreamLiteSepConv2d>(blocks["conv2"]);

        ggml_tensor* h = norm1->forward(ctx, x);
        h              = ggml_silu_inplace(ctx->ggml_ctx, h);
        h              = conv1->forward(ctx, h);

        // temb: [temb_dim, N] -> [2*out_channels, N]
        ggml_tensor* t = ggml_silu(ctx->ggml_ctx, temb);
        t              = time_emb_proj->forward(ctx, t);
        t              = ggml_reshape_4d(ctx->ggml_ctx, t, 1, 1, t->ne[0], t->ne[1]);  // [1, 1, 2C, N]
        h              = ggml_add(ctx->ggml_ctx, h, t);

        h = norm2->forward(ctx, h);
        h = ggml_silu_inplace(ctx->ggml_ctx, h);
        h = conv2->forward(ctx, h);

        if (has_shortcut) {
            auto conv_shortcut = std::dynamic_pointer_cast<Conv2d>(blocks["conv_shortcut"]);
            x                  = conv_shortcut->forward(ctx, x);
        }
        return ggml_add(ctx->ggml_ctx, x, h);
    }
};

// GQA attention with per-head RMS qk-norm. kv_heads == 1.
class DreamLiteAttention : public GGMLBlock {
protected:
    int64_t query_dim;
    int64_t cross_dim;
    int n_head;
    int d_head;
    int n_kv_head;

public:
    DreamLiteAttention(int64_t query_dim, int64_t cross_dim, int n_head, int d_head, int n_kv_head)
        : query_dim(query_dim), cross_dim(cross_dim), n_head(n_head), d_head(d_head), n_kv_head(n_kv_head) {
        int64_t inner    = (int64_t)n_head * d_head;
        int64_t kv_inner = (int64_t)n_kv_head * d_head;
        blocks["to_q"]     = std::shared_ptr<GGMLBlock>(new Linear(query_dim, inner, false));
        blocks["to_k"]     = std::shared_ptr<GGMLBlock>(new Linear(cross_dim, kv_inner, false));
        blocks["to_v"]     = std::shared_ptr<GGMLBlock>(new Linear(cross_dim, kv_inner, false));
        blocks["norm_q"]   = std::shared_ptr<GGMLBlock>(new RMSNorm(d_head, 1e-6f));
        blocks["norm_k"]   = std::shared_ptr<GGMLBlock>(new RMSNorm(d_head, 1e-6f));
        blocks["to_out.0"] = std::shared_ptr<GGMLBlock>(new Linear(inner, query_dim, true));
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* context) {
        auto to_q   = std::dynamic_pointer_cast<Linear>(blocks["to_q"]);
        auto to_k   = std::dynamic_pointer_cast<Linear>(blocks["to_k"]);
        auto to_v   = std::dynamic_pointer_cast<Linear>(blocks["to_v"]);
        auto norm_q = std::dynamic_pointer_cast<RMSNorm>(blocks["norm_q"]);
        auto norm_k = std::dynamic_pointer_cast<RMSNorm>(blocks["norm_k"]);
        auto to_out = std::dynamic_pointer_cast<Linear>(blocks["to_out.0"]);

        ggml_tensor* q = to_q->forward(ctx, x);        // [n_head*d_head, L_q, N]
        ggml_tensor* k = to_k->forward(ctx, context);  // [n_kv_head*d_head, L_k, N]
        ggml_tensor* v = to_v->forward(ctx, context);  // [n_kv_head*d_head, L_k, N]

        int64_t L_q = q->ne[1];
        int64_t L_k = k->ne[1];
        int64_t N   = q->ne[2];

        // per-head RMS norm on q and k
        q = ggml_reshape_4d(ctx->ggml_ctx, q, d_head, n_head, L_q, N);
        q = norm_q->forward(ctx, q);
        q = ggml_reshape_3d(ctx->ggml_ctx, q, (int64_t)n_head * d_head, L_q, N);

        k = ggml_reshape_4d(ctx->ggml_ctx, k, d_head, n_kv_head, L_k, N);
        k = norm_k->forward(ctx, k);
        k = ggml_reshape_3d(ctx->ggml_ctx, k, (int64_t)n_kv_head * d_head, L_k, N);

        ggml_tensor* out = ggml_ext_attention_ext(ctx->ggml_ctx, ctx->backend, q, k, v, n_head, nullptr, false, ctx->flash_attn_enabled);
        out              = to_out->forward(ctx, out);
        return out;
    }
};

// GEGLU feed-forward.
class DreamLiteFeedForward : public GGMLBlock {
public:
    DreamLiteFeedForward(int64_t dim, int mult) {
        int64_t inner       = dim * mult;
        blocks["net.0.proj"] = std::shared_ptr<GGMLBlock>(new Linear(dim, inner * 2, true));
        blocks["net.2"]      = std::shared_ptr<GGMLBlock>(new Linear(inner, dim, true));
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
        auto proj  = std::dynamic_pointer_cast<Linear>(blocks["net.0.proj"]);
        auto net_2 = std::dynamic_pointer_cast<Linear>(blocks["net.2"]);

        ggml_tensor* p   = proj->forward(ctx, x);  // [2*inner, L, N]
        int64_t inner    = p->ne[0] / 2;
        ggml_tensor* a   = ggml_view_3d(ctx->ggml_ctx, p, inner, p->ne[1], p->ne[2], p->nb[1], p->nb[2], 0);
        ggml_tensor* g   = ggml_view_3d(ctx->ggml_ctx, p, inner, p->ne[1], p->ne[2], p->nb[1], p->nb[2], inner * p->nb[0]);
        a                = ggml_cont(ctx->ggml_ctx, a);
        g                = ggml_gelu(ctx->ggml_ctx, ggml_cont(ctx->ggml_ctx, g));
        ggml_tensor* h   = ggml_mul(ctx->ggml_ctx, a, g);
        return net_2->forward(ctx, h);
    }
};

class DreamLiteTransformerBlock : public GGMLBlock {
protected:
    bool use_self_attention;

public:
    DreamLiteTransformerBlock(int64_t dim, int n_head, int d_head, int n_kv_head, int64_t cross_dim, int ff_mult, float norm_eps, bool use_self_attention)
        : use_self_attention(use_self_attention) {
        blocks["norm1"] = std::shared_ptr<GGMLBlock>(new LayerNorm(dim, norm_eps, true, true));
        if (use_self_attention) {
            blocks["attn1"] = std::shared_ptr<GGMLBlock>(new DreamLiteAttention(dim, dim, n_head, d_head, n_kv_head));
        }
        blocks["norm2"] = std::shared_ptr<GGMLBlock>(new LayerNorm(dim, norm_eps, true, true));
        blocks["attn2"] = std::shared_ptr<GGMLBlock>(new DreamLiteAttention(dim, cross_dim, n_head, d_head, n_kv_head));
        blocks["norm3"] = std::shared_ptr<GGMLBlock>(new LayerNorm(dim, norm_eps, true, true));
        blocks["ff"]    = std::shared_ptr<GGMLBlock>(new DreamLiteFeedForward(dim, ff_mult));
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* context) {
        auto norm1 = std::dynamic_pointer_cast<LayerNorm>(blocks["norm1"]);
        auto norm2 = std::dynamic_pointer_cast<LayerNorm>(blocks["norm2"]);
        auto norm3 = std::dynamic_pointer_cast<LayerNorm>(blocks["norm3"]);
        auto attn2 = std::dynamic_pointer_cast<DreamLiteAttention>(blocks["attn2"]);
        auto ff    = std::dynamic_pointer_cast<DreamLiteFeedForward>(blocks["ff"]);

        ggml_tensor* norm_hidden = norm1->forward(ctx, x);
        if (use_self_attention) {
            auto attn1            = std::dynamic_pointer_cast<DreamLiteAttention>(blocks["attn1"]);
            ggml_tensor* attn_out = attn1->forward(ctx, norm_hidden, norm_hidden);
            x                     = ggml_add(ctx->ggml_ctx, attn_out, x);
        } else {
            // DreamLite "remove self-attention" path: normalized state replaces hidden (no residual).
            x = norm_hidden;
        }

        ggml_tensor* norm2_hidden = norm2->forward(ctx, x);
        ggml_tensor* cross_out    = attn2->forward(ctx, norm2_hidden, context);
        x                         = ggml_add(ctx->ggml_ctx, cross_out, x);

        ggml_tensor* norm3_hidden = norm3->forward(ctx, x);
        ggml_tensor* ff_out       = ff->forward(ctx, norm3_hidden);
        x                         = ggml_add(ctx->ggml_ctx, ff_out, x);
        return x;
    }
};

// Transformer2DModel with use_linear_projection.
class DreamLiteTransformer2D : public GGMLBlock {
protected:
    int64_t in_channels;
    int depth;
    int num_groups;

public:
    DreamLiteTransformer2D(int64_t in_channels, int n_head, int d_head, int n_kv_head, int depth, int64_t cross_dim, int ff_mult, int num_groups, float norm_eps, bool use_self_attention)
        : in_channels(in_channels), depth(depth), num_groups(num_groups) {
        blocks["norm"]     = std::shared_ptr<GGMLBlock>(new GroupNorm(num_groups, in_channels, 1e-6f));
        blocks["proj_in"]  = std::shared_ptr<GGMLBlock>(new Linear(in_channels, in_channels, true));
        blocks["proj_out"] = std::shared_ptr<GGMLBlock>(new Linear(in_channels, in_channels, true));
        for (int i = 0; i < depth; i++) {
            blocks["transformer_blocks." + std::to_string(i)] =
                std::shared_ptr<GGMLBlock>(new DreamLiteTransformerBlock(in_channels, n_head, d_head, n_kv_head, cross_dim, ff_mult, norm_eps, use_self_attention));
        }
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* context) {
        auto norm     = std::dynamic_pointer_cast<GroupNorm>(blocks["norm"]);
        auto proj_in  = std::dynamic_pointer_cast<Linear>(blocks["proj_in"]);
        auto proj_out = std::dynamic_pointer_cast<Linear>(blocks["proj_out"]);

        ggml_tensor* residual = x;
        int64_t w             = x->ne[0];
        int64_t h             = x->ne[1];
        int64_t c             = x->ne[2];
        int64_t n             = x->ne[3];

        x = norm->forward(ctx, x);
        // [w, h, c, n] -> [c, w*h, n]
        x = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, x, 1, 2, 0, 3));  // [c, w, h, n]
        x = ggml_reshape_3d(ctx->ggml_ctx, x, c, w * h, n);
        x = proj_in->forward(ctx, x);

        for (int i = 0; i < depth; i++) {
            auto block = std::dynamic_pointer_cast<DreamLiteTransformerBlock>(blocks["transformer_blocks." + std::to_string(i)]);
            x          = block->forward(ctx, x, context);
        }

        x = proj_out->forward(ctx, x);
        // [c, w*h, n] -> [w, h, c, n]
        x = ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, x, 1, 0, 2, 3));  // [w*h, c, n]
        x = ggml_reshape_4d(ctx->ggml_ctx, x, w, h, c, n);

        return ggml_add(ctx->ggml_ctx, x, residual);
    }
};

class DreamLiteUNet : public GGMLBlock {
protected:
    DreamLiteUNetConfig config;

public:
    DreamLiteUNet(const DreamLiteUNetConfig& config)
        : config(config) {
        int num_blocks = (int)config.block_out_channels.size();
        int mc         = config.block_out_channels[0];

        // conv_in / conv_out / norm_out
        blocks["conv_in"]       = std::shared_ptr<GGMLBlock>(new Conv2d(config.in_channels, mc, {3, 3}, {1, 1}, {1, 1}, {1, 1}, true));
        blocks["conv_norm_out"] = std::shared_ptr<GGMLBlock>(new GroupNorm(config.norm_num_groups, mc, config.norm_eps));
        blocks["conv_out"]      = std::shared_ptr<GGMLBlock>(new Conv2d(mc, config.out_channels, {3, 3}, {1, 1}, {1, 1}, {1, 1}, true));

        // time embedding
        blocks["time_embedding.linear_1"] = std::shared_ptr<GGMLBlock>(new Linear(mc, config.time_embed_dim, true));
        blocks["time_embedding.linear_2"] = std::shared_ptr<GGMLBlock>(new Linear(config.time_embed_dim, config.time_embed_dim, true));

        // add embedding (addition_embed_type == "time")
        blocks["add_embedding.linear_1"] = std::shared_ptr<GGMLBlock>(new Linear(config.projection_class_emb_dim, config.time_embed_dim, true));
        blocks["add_embedding.linear_2"] = std::shared_ptr<GGMLBlock>(new Linear(config.time_embed_dim, config.time_embed_dim, true));

        // encoder_hid_proj (text_proj_rms)
        blocks["encoder_hid_proj.0"] = std::shared_ptr<GGMLBlock>(new Linear(config.encoder_hid_dim, config.cross_attention_dim, true));
        blocks["encoder_hid_proj.1"] = std::shared_ptr<GGMLBlock>(new RMSNorm(config.cross_attention_dim, 1e-5f));

        int d_head    = config.attention_head_dim;
        int n_kv_head = config.num_kv_heads;
        int ngroups   = config.norm_num_groups;
        float eps     = config.norm_eps;
        int temb      = config.time_embed_dim;

        // ---- down blocks ----
        int prev_ch = mc;
        for (int b = 0; b < num_blocks; b++) {
            int out_ch   = config.block_out_channels[b];
            int heads    = config.attention_heads[b];
            int depth    = config.transformer_layers[b];
            bool selfatt = config.down_self_attn[b];
            for (int r = 0; r < config.layers_per_block; r++) {
                std::string p = "down_blocks." + std::to_string(b) + ".";
                blocks[p + "resnets." + std::to_string(r)] =
                    std::shared_ptr<GGMLBlock>(new DreamLiteResnetBlock(prev_ch, out_ch, temb, ngroups, eps));
                blocks[p + "attentions." + std::to_string(r)] =
                    std::shared_ptr<GGMLBlock>(new DreamLiteTransformer2D(out_ch, heads, d_head, n_kv_head, depth, config.cross_attention_dim, config.ff_mult, ngroups, eps, selfatt));
                prev_ch = out_ch;
            }
            if (b != num_blocks - 1) {
                blocks["down_blocks." + std::to_string(b) + ".downsamplers.0.conv"] =
                    std::shared_ptr<GGMLBlock>(new Conv2d(out_ch, out_ch, {3, 3}, {2, 2}, {1, 1}, {1, 1}, true));
            }
        }

        // ---- mid block ----
        {
            int mid_ch = config.block_out_channels[num_blocks - 1];
            int heads  = config.attention_heads[num_blocks - 1];
            int depth  = config.transformer_layers[num_blocks - 1];
            blocks["mid_block.resnets.0"]    = std::shared_ptr<GGMLBlock>(new DreamLiteResnetBlock(mid_ch, mid_ch, temb, ngroups, eps));
            blocks["mid_block.attentions.0"] = std::shared_ptr<GGMLBlock>(new DreamLiteTransformer2D(mid_ch, heads, d_head, n_kv_head, depth, config.cross_attention_dim, config.ff_mult, ngroups, eps, true));
            blocks["mid_block.resnets.1"]    = std::shared_ptr<GGMLBlock>(new DreamLiteResnetBlock(mid_ch, mid_ch, temb, ngroups, eps));
        }

        // ---- up blocks ----
        // Recompute the down-path skip channel stack to size up-block resnet inputs.
        std::vector<int> skip_channels;
        skip_channels.push_back(mc);  // conv_in output
        {
            int pc = mc;
            for (int b = 0; b < num_blocks; b++) {
                int out_ch = config.block_out_channels[b];
                for (int r = 0; r < config.layers_per_block; r++) {
                    skip_channels.push_back(out_ch);
                    pc = out_ch;
                }
                if (b != num_blocks - 1) {
                    skip_channels.push_back(out_ch);
                }
                (void)pc;
            }
        }

        bool up_self_attn[3] = {true, false, false};
        bool up_has_attn[3]  = {true, true, false};
        int up_prev          = config.block_out_channels[num_blocks - 1];  // from mid
        for (int b = 0; b < num_blocks; b++) {
            int rev    = num_blocks - 1 - b;
            int out_ch = config.block_out_channels[rev];
            int heads  = config.attention_heads[rev];
            int depth  = config.transformer_layers[rev];
            for (int r = 0; r < config.layers_per_block + 1; r++) {
                int skip   = skip_channels.back();
                skip_channels.pop_back();
                int in_ch  = up_prev + skip;
                std::string p = "up_blocks." + std::to_string(b) + ".";
                blocks[p + "resnets." + std::to_string(r)] =
                    std::shared_ptr<GGMLBlock>(new DreamLiteResnetBlock(in_ch, out_ch, temb, ngroups, eps));
                if (up_has_attn[b]) {
                    blocks[p + "attentions." + std::to_string(r)] =
                        std::shared_ptr<GGMLBlock>(new DreamLiteTransformer2D(out_ch, heads, d_head, n_kv_head, depth, config.cross_attention_dim, config.ff_mult, ngroups, eps, up_self_attn[b]));
                }
                up_prev = out_ch;
            }
            if (b != num_blocks - 1) {
                blocks["up_blocks." + std::to_string(b) + ".upsamplers.0.conv"] =
                    std::shared_ptr<GGMLBlock>(new Conv2d(out_ch, out_ch, {3, 3}, {1, 1}, {1, 1}, {1, 1}, true));
            }
        }
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx,
                         ggml_tensor* x,          // [W, H, in_channels, N]
                         ggml_tensor* timesteps,  // [N]
                         ggml_tensor* context,    // [encoder_hid_dim, L, N]
                         ggml_tensor* time_ids) { // [2, N]
        int num_blocks = (int)config.block_out_channels.size();

        // --- time embedding ---
        auto t_lin1 = std::dynamic_pointer_cast<Linear>(blocks["time_embedding.linear_1"]);
        auto t_lin2 = std::dynamic_pointer_cast<Linear>(blocks["time_embedding.linear_2"]);
        ggml_tensor* t_emb = ggml_ext_timestep_embedding(ctx->ggml_ctx, timesteps, config.block_out_channels[0], 10000, 1.0f);  // [mc, N]
        ggml_tensor* emb   = t_lin1->forward(ctx, t_emb);
        emb                = ggml_silu_inplace(ctx->ggml_ctx, emb);
        emb                = t_lin2->forward(ctx, emb);  // [time_embed_dim, N]

        // --- add embedding (time_ids) ---
        auto a_lin1 = std::dynamic_pointer_cast<Linear>(blocks["add_embedding.linear_1"]);
        auto a_lin2 = std::dynamic_pointer_cast<Linear>(blocks["add_embedding.linear_2"]);
        int64_t N            = time_ids->ne[1];
        ggml_tensor* ids_flat = ggml_reshape_1d(ctx->ggml_ctx, time_ids, time_ids->ne[0] * N);  // [2*N]
        ggml_tensor* add_t    = ggml_ext_timestep_embedding(ctx->ggml_ctx, ids_flat, config.addition_time_embed_dim, 10000, 1.0f);  // [256, 2*N]
        add_t                 = ggml_reshape_2d(ctx->ggml_ctx, add_t, config.projection_class_emb_dim, N);  // [512, N]
        ggml_tensor* aug      = a_lin1->forward(ctx, add_t);
        aug                   = ggml_silu_inplace(ctx->ggml_ctx, aug);
        aug                   = a_lin2->forward(ctx, aug);  // [time_embed_dim, N]
        emb                   = ggml_add(ctx->ggml_ctx, emb, aug);

        // --- encoder hidden states ---
        auto hid_proj = std::dynamic_pointer_cast<Linear>(blocks["encoder_hid_proj.0"]);
        auto hid_norm = std::dynamic_pointer_cast<RMSNorm>(blocks["encoder_hid_proj.1"]);
        context       = hid_proj->forward(ctx, context);
        context       = hid_norm->forward(ctx, context);  // [cross_attention_dim, L, N]

        // --- conv_in ---
        auto conv_in = std::dynamic_pointer_cast<Conv2d>(blocks["conv_in"]);
        ggml_tensor* h = conv_in->forward(ctx, x);

        std::vector<ggml_tensor*> skips;
        skips.push_back(h);

        // --- down blocks ---
        for (int b = 0; b < num_blocks; b++) {
            bool has_attn = true;  // all down blocks have attentions
            for (int r = 0; r < config.layers_per_block; r++) {
                std::string p = "down_blocks." + std::to_string(b) + ".";
                auto resnet   = std::dynamic_pointer_cast<DreamLiteResnetBlock>(blocks[p + "resnets." + std::to_string(r)]);
                h             = resnet->forward(ctx, h, emb);
                if (has_attn) {
                    auto attn = std::dynamic_pointer_cast<DreamLiteTransformer2D>(blocks[p + "attentions." + std::to_string(r)]);
                    h         = attn->forward(ctx, h, context);
                }
                skips.push_back(h);
            }
            if (b != num_blocks - 1) {
                auto down = std::dynamic_pointer_cast<Conv2d>(blocks["down_blocks." + std::to_string(b) + ".downsamplers.0.conv"]);
                h         = down->forward(ctx, h);
                skips.push_back(h);
            }
        }

        // --- mid block ---
        {
            auto r0 = std::dynamic_pointer_cast<DreamLiteResnetBlock>(blocks["mid_block.resnets.0"]);
            auto a0 = std::dynamic_pointer_cast<DreamLiteTransformer2D>(blocks["mid_block.attentions.0"]);
            auto r1 = std::dynamic_pointer_cast<DreamLiteResnetBlock>(blocks["mid_block.resnets.1"]);
            h       = r0->forward(ctx, h, emb);
            h       = a0->forward(ctx, h, context);
            h       = r1->forward(ctx, h, emb);
        }

        // --- up blocks ---
        bool up_has_attn[3] = {true, true, false};
        for (int b = 0; b < num_blocks; b++) {
            for (int r = 0; r < config.layers_per_block + 1; r++) {
                ggml_tensor* skip = skips.back();
                skips.pop_back();
                h = ggml_concat(ctx->ggml_ctx, h, skip, 2);  // concat on channel dim
                std::string p = "up_blocks." + std::to_string(b) + ".";
                auto resnet   = std::dynamic_pointer_cast<DreamLiteResnetBlock>(blocks[p + "resnets." + std::to_string(r)]);
                h             = resnet->forward(ctx, h, emb);
                if (up_has_attn[b]) {
                    auto attn = std::dynamic_pointer_cast<DreamLiteTransformer2D>(blocks[p + "attentions." + std::to_string(r)]);
                    h         = attn->forward(ctx, h, context);
                }
            }
            if (b != num_blocks - 1) {
                h         = ggml_upscale(ctx->ggml_ctx, h, 2, GGML_SCALE_MODE_NEAREST);
                auto up   = std::dynamic_pointer_cast<Conv2d>(blocks["up_blocks." + std::to_string(b) + ".upsamplers.0.conv"]);
                h         = up->forward(ctx, h);
            }
        }

        // --- out ---
        auto norm_out = std::dynamic_pointer_cast<GroupNorm>(blocks["conv_norm_out"]);
        auto conv_out = std::dynamic_pointer_cast<Conv2d>(blocks["conv_out"]);
        h             = norm_out->forward(ctx, h);
        h             = ggml_silu_inplace(ctx->ggml_ctx, h);
        h             = conv_out->forward(ctx, h);
        return h;
    }
};

struct DreamLiteUNetRunner : public DiffusionModelRunner {
    DreamLiteUNetConfig config;
    DreamLiteUNet unet;

    DreamLiteUNetRunner(ggml_backend_t backend,
                        const String2TensorStorage& tensor_storage_map = {},
                        const std::string prefix                       = "",
                        SDVersion version                              = VERSION_DREAMLITE,
                        std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : DiffusionModelRunner(backend, prefix, weight_manager),
          unet(config) {
        config.version = version;
        unet.init(params_ctx, tensor_storage_map, prefix);
    }

    std::string get_desc() override {
        return "dreamlite_unet";
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
        unet.get_param_tensors(tensors, prefix);
    }

    ggml_cgraph* build_graph(const sd::Tensor<float>& x_tensor,
                             const sd::Tensor<float>& timesteps_tensor,
                             const sd::Tensor<float>& context_tensor,
                             const sd::Tensor<float>& y_tensor,
                             const sd::Tensor<float>* c_concat_tensor) {
        ggml_cgraph* gf = new_graph_custom(DREAMLITE_GRAPH_SIZE);

        ggml_tensor* x         = make_input(x_tensor);
        ggml_tensor* timesteps = make_input(timesteps_tensor);
        ggml_tensor* context   = make_input(context_tensor);
        ggml_tensor* time_ids  = make_input(y_tensor);

        auto runner_ctx = get_context();

        // DreamLite performs a horizontal (width-axis) concatenation of the noisy
        // latents with a conditioning image latent (zeros for plain text-to-image,
        // the encoded reference image for editing), forming a side-by-side diptych.
        // The UNet processes the doubled-width tensor and the left half is kept.
        const int64_t W = x->ne[0];
        ggml_tensor* cond_img;
        if (c_concat_tensor != nullptr) {
            cond_img = make_input(*c_concat_tensor);
        } else {
            cond_img = ggml_scale(runner_ctx.ggml_ctx, x, 0.0f);
        }
        ggml_tensor* model_input = ggml_concat(runner_ctx.ggml_ctx, x, cond_img, 0);

        ggml_tensor* out = unet.forward(&runner_ctx, model_input, timesteps, context, time_ids);

        // crop back to the left (latent) half along the width axis
        out = ggml_cont(runner_ctx.ggml_ctx,
                        ggml_view_4d(runner_ctx.ggml_ctx,
                                     out,
                                     W,
                                     out->ne[1],
                                     out->ne[2],
                                     out->ne[3],
                                     out->nb[1],
                                     out->nb[2],
                                     out->nb[3],
                                     0));
        ggml_build_forward_expand(gf, out);
        return gf;
    }

    sd::Tensor<float> compute(int n_threads,
                              const DiffusionParams& diffusion_params) override {
        GGML_ASSERT(diffusion_params.x != nullptr);
        GGML_ASSERT(diffusion_params.timesteps != nullptr);
        GGML_ASSERT(diffusion_params.context != nullptr);
        GGML_ASSERT(diffusion_params.y != nullptr);
        const auto& x         = *diffusion_params.x;
        const sd::Tensor<float>* c_concat = diffusion_params.c_concat;
        auto get_graph        = [&]() -> ggml_cgraph* {
            return build_graph(x,
                               *diffusion_params.timesteps,
                               *diffusion_params.context,
                               *diffusion_params.y,
                               c_concat);
        };
        return restore_trailing_singleton_dims(GGMLRunner::compute<float>(get_graph, n_threads, false, false, false), x.dim());
    }
};

#endif  // __SD_MODEL_DIFFUSION_DREAMLITE_HPP__
