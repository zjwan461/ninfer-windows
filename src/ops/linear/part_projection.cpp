#include "ops/linear/part_projection.h"

#include "core/qtype.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops::detail {

bool gguf_parts(const PartProjectionWeights& weights) {
    if (weights.parts.empty()) { throw std::invalid_argument("a part projection needs parts"); }
    return std::all_of(weights.parts.begin(), weights.parts.end(),
                       [](const ProjectionPart& part) { return is_gguf(part.weight.qtype); });
}

void project_parts(const Tensor& x, const PartProjectionWeights& weights,
                   std::span<Tensor* const> outputs, WorkspaceArena& workspace,
                   cudaStream_t stream) {
    if (weights.parts.empty()) { throw std::invalid_argument("a part projection needs parts"); }
    const std::int32_t columns = x.ne[1];
    if (gguf_parts(weights)) {
        // All parts are GGUF block matrices: project them as one batch, so the activation is
        // quantized to q8_1 once per layout instead of once per part and the products share their
        // launches.
        std::vector<GgufProduct> products;
        products.reserve(weights.parts.size());
        for (const auto& part : weights.parts) {
            if (part.output < 0 || std::size_t(part.output) >= outputs.size()) {
                throw std::invalid_argument("a part projection names an output that does not exist");
            }
            GgufProduct product;
            product.weight = &part.weight;
            product.out    = outputs[std::size_t(part.output)];
            product.row    = part.row;
            products.push_back(product);
        }
        gguf_project(x, products, workspace, stream);
        return;
    }
    for (const auto& part : weights.parts) {
        const auto& weight = part.weight;
        if (part.output < 0 || std::size_t(part.output) >= outputs.size()) {
            throw std::invalid_argument("a part projection names an output that does not exist");
        }
        Tensor& out = *outputs[std::size_t(part.output)];
        if (out.dtype != DType::BF16 || !out.is_contiguous() || out.ne[1] != columns ||
            part.row < 0 || part.row + weight.n > out.ne[0]) {
            throw std::invalid_argument("a part projection writes outside its output rows");
        }
        // Tensor's fastest axis is ne[0] (ggml's convention), so a part's rows are contiguous only
        // when it owns the output's whole row set or there is a single column; otherwise each
        // column needs its own copy of the part's rows.
        if (out.ne[1] == 1 || (part.row == 0 && weight.n == out.ne[0])) {
            Tensor rows(static_cast<std::byte*>(out.data) +
                            std::size_t(part.row) * std::size_t(out.nb[0]),
                        DType::BF16, {weight.n, columns});
            linear(x, weight, rows, weights.policy, workspace, stream);
            continue;
        }
        auto scope     = workspace.scope();
        Tensor block   = workspace.alloc(DType::BF16, {weight.n, columns});
        linear(x, weight, block, weights.policy, workspace, stream);
        const auto status = cudaMemcpy2DAsync(
            static_cast<std::byte*>(out.data) + std::size_t(part.row) * std::size_t(out.nb[0]),
            static_cast<std::size_t>(out.nb[1]), block.data,
            static_cast<std::size_t>(block.nb[1]),
            std::size_t(weight.n) * sizeof(std::uint16_t), std::size_t(columns),
            cudaMemcpyDeviceToDevice, stream);
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("part projection copy: ") +
                                     cudaGetErrorString(status));
        }
    }
}

std::size_t project_parts_workspace_bytes(const PartProjectionWeights& weights,
                                          std::int32_t min_tokens, std::int32_t max_tokens) {
    if (!weights.parts.empty() && gguf_parts(weights)) {
        std::vector<GgufShape> shapes;
        shapes.reserve(weights.parts.size());
        for (const auto& part : weights.parts) {
            shapes.push_back({part.weight.qtype, part.weight.n, part.weight.k});
        }
        return gguf_project_workspace_bytes(shapes, min_tokens, max_tokens);
    }
    std::size_t widest = 0;
    for (const auto& part : weights.parts) {
        widest = std::max(widest, linear_workspace_capacity_bytes(
                                      part.weight.qtype, part.weight.n, part.weight.k,
                                      weights.policy, min_tokens, max_tokens));
    }
    return widest;
}

} // namespace ninfer::ops::detail