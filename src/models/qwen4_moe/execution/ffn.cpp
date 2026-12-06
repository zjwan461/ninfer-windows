#include "models/qwen4_moe/execution/ffn.h"
#include <cstdio>

#include "core/layout.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm_swiglu_mlp.h"
#include "ninfer/ops/silu_mul.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/part_projection.h"

#include <array>
#include <stdexcept>

namespace ninfer::models::qwen4_moe::execution {

std::size_t ffn_workspace_bytes(const FfnParameters& parameters, std::int32_t first,
                                std::int32_t last, bool mtp) {
    if (first <= 0 || last < first) { throw std::invalid_argument("FFN: invalid column interval"); }
    if (const auto* moe = std::get_if<ops::SparseMoeWeights>(&parameters)) {
        return ops::sparse_moe_workspace_capacity_bytes(moe->routed_gate_up.qtype,
                                                        moe->routed_down.qtype, first, last);
    }
    const auto& p    = std::get<DenseParameters>(parameters);
    const auto& down = p.down.weight;
    if (p.gate_up_parts) {
        // Gate and up are separate parents (mixed GGUF types): one fused product with the
        // silu(gate) * up epilogue when both are block matrices, otherwise two products and silu_mul.
        const auto& parts = *p.gate_up_parts;
        const auto& gate  = parts.parts[0].weight;
        const auto& up    = parts.parts[1].weight;
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::BF16, {gate.n, last});
        (void)layout.alloc(DType::BF16, {down.n, last});
        {
            auto scope = layout.scope();
            if (is_gguf(gate.qtype) && is_gguf(up.qtype)) {
                const ops::detail::GgufShape gate_shape{gate.qtype, gate.n, gate.k};
                const ops::detail::GgufShape up_shape{up.qtype, up.n, up.k};
                (void)layout.alloc_bytes(ops::detail::gguf_swiglu_workspace_bytes(
                    gate_shape, &up_shape, first, last));
            } else {
                (void)layout.alloc(DType::BF16, {gate.n, last});
                (void)layout.alloc_bytes(ops::detail::project_parts_workspace_bytes(parts, first,
                                                                                   last));
            }
            (void)layout.alloc_bytes(ops::linear_add_workspace_capacity_bytes(
                down.qtype, down.n, down.k, p.down.policy, first, last));
        }
        return layout.peak_bytes(1);
    }
    const auto& gu = p.gate_up.weight;
    WorkspaceLayoutBuilder layout;
    if (mtp) {
        (void)layout.alloc(DType::BF16, {gu.n, last});
        {
            auto scope = layout.scope();
            (void)layout.alloc_bytes(ops::linear_workspace_capacity_bytes(
                gu.qtype, gu.n, gu.k, p.gate_up.policy, first, last));
        }
        (void)layout.alloc(DType::BF16, {gu.n / 2, last});
        (void)layout.alloc(DType::BF16, {down.n, last});
        (void)layout.alloc_bytes(ops::linear_workspace_capacity_bytes(down.qtype, down.n, down.k,
                                                                      p.down.policy, first, last));
    } else if (ffn_fuses_rmsnorm(parameters)) {
        return ops::rmsnorm_swiglu_mlp_workspace_capacity_bytes(
            gu.qtype, down.qtype, gu.n, gu.k, p.gate_up.policy, p.down.policy, first, last);
    } else {
        (void)layout.alloc(DType::BF16, {gu.n / 2, last});
        {
            auto scope = layout.scope();
            (void)layout.alloc_bytes(ops::linear_swiglu_workspace_capacity_bytes(
                gu.qtype, gu.n, gu.k, p.gate_up.policy, first, last));
        }
        {
            auto scope = layout.scope();
            (void)layout.alloc_bytes(ops::linear_add_workspace_capacity_bytes(
                down.qtype, down.n, down.k, p.down.policy, first, last));
        }
    }
    return layout.peak_bytes(1);
}

bool ffn_fuses_rmsnorm(const FfnParameters& parameters) {
    const auto* p = std::get_if<DenseParameters>(&parameters);
    return p != nullptr && !p->gate_up_parts &&
           ops::rmsnorm_swiglu_mlp_accepts(p->gate_up.weight.qtype, p->gate_up.policy,
                                           p->down.weight.qtype, p->down.policy);
}

void normalized_ffn(const ops::RmsNormPrologue& norm, const FfnParameters& parameters,
                    Tensor& residual, WorkspaceArena& workspace, cudaStream_t stream) {
    const auto& p = std::get<DenseParameters>(parameters);
    ops::rmsnorm_swiglu_mlp(norm, p.gate_up.weight, p.gate_up.policy, p.down.weight, p.down.policy,
                            residual, workspace, stream);
}

void ffn(const Tensor& hidden, const FfnParameters& parameters, Tensor& residual,
         const ops::SparseMoeHints& hints, WorkspaceArena& workspace, cudaStream_t stream,
         bool mtp) {
    auto scope         = workspace.scope();
    const auto columns = hidden.ne[1];

    if (const auto* moe = std::get_if<ops::SparseMoeWeights>(&parameters)) {
        const auto storage =
            workspace.alloc_bytes(ffn_workspace_bytes(parameters, columns, columns));
        WorkspaceArena scratch(storage);
        ops::sparse_moe(hidden, *moe, ops::SparseMoeEpilogue::AddResidual, residual, hints, scratch,
                        stream);
        return;
    }
    const auto& p    = std::get<DenseParameters>(parameters);
    const auto& down = p.down.weight;
    if (p.gate_up_parts) {
        const auto& parts = *p.gate_up_parts;
        const auto& gate  = parts.parts[0].weight;
        const auto& up    = parts.parts[1].weight;
        Tensor activation = workspace.alloc(DType::BF16, {gate.n, columns});
        if (is_gguf(gate.qtype) && is_gguf(up.qtype)) {
            // One fused product with the silu(self) * up epilogue: the activation is quantized once
            // and no BF16 intermediate of either projection is written.
            auto call = workspace.scope();
            ops::detail::gguf_swiglu(hidden, gate, &up, activation, workspace, stream);
        } else {
            Tensor gate_out = workspace.alloc(DType::BF16, {gate.n, columns});
            Tensor up_out   = workspace.alloc(DType::BF16, {up.n, columns});
            {
                auto call        = workspace.scope();
                std::array<Tensor*, 2> outs{&gate_out, &up_out};
                ops::detail::project_parts(hidden, parts, outs, workspace, stream);
            }
            ops::silu_mul(gate_out, up_out, activation, stream);
        }
        ops::linear_add(activation, down, residual, p.down.policy, workspace, stream);
        return;
    }
    const auto& gu = p.gate_up.weight;
    if (mtp) {
        Tensor gate_up = workspace.alloc(DType::BF16, {gu.n, columns});
        {
            auto call = workspace.scope();
            ops::linear(hidden, gu, gate_up, p.gate_up.policy, workspace, stream);
        }
        Tensor activation = workspace.alloc(DType::BF16, {gu.n / 2, columns});
        ops::silu_mul(gate_up.slice(0, 0, gu.n / 2), gate_up.slice(0, gu.n / 2, gu.n / 2),
                      activation, stream);
        Tensor delta = workspace.alloc(DType::BF16, {down.n, columns});
        ops::linear(activation, down, delta, p.down.policy, workspace, stream);
        ops::residual_add(delta, residual, stream);
        return;
    }
    Tensor activation = workspace.alloc(DType::BF16, {gu.n / 2, columns});
    Tensor input      = hidden;
    {
        auto call = workspace.scope();
        ops::linear_swiglu(input, gu, activation, p.gate_up.policy, workspace, stream);
    }
    ops::linear_add(activation, down, residual, p.down.policy, workspace, stream);
}

} // namespace ninfer::models::qwen4_moe::execution
