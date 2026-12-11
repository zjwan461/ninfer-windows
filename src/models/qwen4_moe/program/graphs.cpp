#include "models/qwen4_moe/program/program_impl.h"
#include "models/qwen4_moe/program/context_work.h"
#include "models/qwen4_moe/program/context.h"
#include "models/qwen4_moe/program/planning/graph_profiles.h"
#include "core/nvtx.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen4_moe::detail {

namespace {

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label);

template <class Prepare>
void instantiate_graph_family(DecodeGraphFamily& family, const char* label, DeviceContext& device,
                              Prepare&& prepare);

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label) {
    if (profiles.empty() || profiles.front().min != 0 || profiles.back().max != max_frontier) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage has invalid endpoints");
    }
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (profiles[i].min > profiles[i].max ||
            (i != 0 && profiles[i].min != profiles[i - 1].max + 1)) {
            throw std::logic_error(std::string(label) + " CUDA Graph coverage has a gap");
        }
    }
}

template <class Prepare>
void instantiate_graph_family(DecodeGraphFamily& family, const char* label, DeviceContext& device,
                              Prepare&& prepare) {
    if (family.profiles.empty()) {
        throw std::logic_error(std::string(label) + " CUDA Graph family has no profiles");
    }

    for (std::size_t i = 0; i < family.profiles.size(); ++i) {
        DecodeGraphProfile& profile = family.profiles[i];
        if (!profile.definition.ready()) {
            throw std::logic_error(std::string(label) + " CUDA Graph definition is empty");
        }
        const auto existing =
            std::find_if(family.topologies.begin(), family.topologies.end(),
                         [&](const DecodeGraphTopology& topology) {
                             return topology.topology_class == profile.topology_class;
                         });
        if (existing != family.topologies.end()) { continue; }

        family.topologies.emplace_back();
        DecodeGraphTopology& topology = family.topologies.back();
        topology.topology_class       = profile.topology_class;
        topology.executable.instantiate(profile.definition);
        topology.installed_profile = i;
    }

    const auto install_and_upload = [&](DecodeGraphTopology& topology, std::size_t profile_index) {
        DecodeGraphProfile& profile = family.profiles[profile_index];
        if (topology.installed_profile != profile_index) {
            if (topology.updatable) {
                try {
                    topology.executable.update(profile.definition);
                } catch (const std::exception& error) {
                    // Not every profile of a class captures the same kernel sequence: an attention
                    // route can change inside the range, and a block format without an integer
                    // kernel takes a different product at different widths. CUDA refuses to patch
                    // one executable into the other, so this class stops sharing and instantiates
                    // per profile - slower to build, identical at run time.
                    (void)error;
                    topology.updatable = false;
                    topology.executable.instantiate(profile.definition);
                }
            } else {
                topology.executable.instantiate(profile.definition);
            }
            topology.installed_profile = profile_index;
        }
        topology.executable.upload(device.stream);
        device.synchronize();
    };

    for (DecodeGraphTopology& topology : family.topologies) {
        std::optional<std::size_t> first_profile;
        for (std::size_t i = 0; i < family.profiles.size(); ++i) {
            if (family.profiles[i].topology_class == topology.topology_class) {
                if (!first_profile) {
                    first_profile = i;
                    install_and_upload(topology, i);

                    DecodeGraphProfile& profile = family.profiles[i];
                    prepare(profile.min_execution_frontier, profile.batch_size);
                    device.synchronize();
                    topology.executable.launch(device.stream);
                    device.synchronize();
                    continue;
                }
                install_and_upload(topology, i);
            }
        }
        if (!first_profile) {
            throw std::logic_error(std::string(label) + " CUDA Graph topology has no definitions");
        }
        if (topology.installed_profile != *first_profile) {
            install_and_upload(topology, *first_profile);
        }
    }
}

} // namespace

void ProgramImpl::prepare_ple_scratch() {
    const auto& ple = parameters.model.config().text.ple;
    if (!ple.has_value()) { return; }
    const std::int32_t channels =
        static_cast<std::int32_t>(parameters.model.config().text.residual_width());
    const std::int32_t conv = static_cast<std::int32_t>(ple->conv_state_length());
    const std::int32_t max_round =
        static_cast<std::int32_t>(std::max({std::uint32_t{1}, prefill_chunk, verify_window + 1U}));
    const std::size_t state_bytes     = static_cast<std::size_t>(channels) * conv * 2;
    const std::size_t round_bytes     = static_cast<std::size_t>(channels) * max_round * 2;
    const std::size_t history_bytes   = static_cast<std::size_t>(channels) *
                                      execution::kPleHistoryColumns * 2;
    // One slice per lane: a round that serves several requests stages them side by side.
    const std::int32_t lanes = static_cast<std::int32_t>(std::max(1U, max_concurrency));
    ple_state_storage     = DeviceBuffer(state_bytes * static_cast<std::size_t>(lanes));
    ple_embedding_storage = DeviceBuffer(round_bytes * static_cast<std::size_t>(lanes));
    ple_snapshot_storage  = DeviceBuffer(state_bytes * static_cast<std::size_t>(lanes));
    ple_record_storage    = DeviceBuffer(round_bytes * static_cast<std::size_t>(lanes));
    ple_history_storage   = DeviceBuffer(history_bytes * static_cast<std::size_t>(lanes));
    ple_scratch.state     = {ple_state_storage.p, ple_state_storage.bytes};
    ple_scratch.embedding = {ple_embedding_storage.p, ple_embedding_storage.bytes};
    ple_scratch.snapshot  = {ple_snapshot_storage.p, ple_snapshot_storage.bytes};
    ple_scratch.record    = {ple_record_storage.p, ple_record_storage.bytes};
    ple_scratch.history   = {ple_history_storage.p, ple_history_storage.bytes};
    ple_scratch.lanes     = lanes;
    ple_scratch.state_stride     = state_bytes;
    ple_scratch.embedding_stride = round_bytes;
    ple_scratch.snapshot_stride  = state_bytes;
    ple_scratch.record_stride    = round_bytes;
    ple_scratch.history_stride   = history_bytes;

    execution::bind_ple_scratch(ple_capture_runtime, ple_scratch);
    ple_capture_runtime.state_width       = channels;
    ple_capture_runtime.conv_length       = conv;
    ple_capture_runtime.state_ready       = true;
    ple_capture_runtime.history_frontier  = static_cast<std::int32_t>(capacity);
    ple_capture_runtime.history_valid_from = 0;
    // The probe must not read whatever an earlier run left in the planes.
    CUDA_CHECK(cudaMemsetAsync(ple_state_storage.p, 0, state_bytes, device.stream));
    CUDA_CHECK(cudaMemsetAsync(ple_snapshot_storage.p, 0, state_bytes, device.stream));
    CUDA_CHECK(cudaMemsetAsync(ple_history_storage.p, 0, history_bytes, device.stream));
    device.synchronize();
}

execution::PlePlan ProgramImpl::capture_ple_plan(std::int32_t tokens) const {
    const auto& ple = parameters.model.config().text.ple;
    if (!ple.has_value() || ple_scratch.state.p == nullptr) { return {}; }
    const std::int32_t channels =
        static_cast<std::int32_t>(parameters.model.config().text.residual_width());
    const std::int32_t conv = static_cast<std::int32_t>(ple->conv_state_length());
    if (!ple_scratch.embedding || ple_scratch.embedding.bytes <
            static_cast<std::size_t>(channels) * static_cast<std::size_t>(tokens) * 2) {
        return {};
    }
    const std::int32_t embed_width = static_cast<std::int32_t>(parameters.model.config().text.hidden_size);
    execution::PlePlan plan;
    plan.embedding[0] = Tensor(ple_scratch.embedding.p, DType::BF16, {embed_width, tokens});
    plan.state[0]    = Tensor(ple_scratch.state.p, DType::BF16, {channels, conv});
    plan.snapshot[0] = Tensor(ple_scratch.snapshot.p, DType::BF16, {channels, conv});
    plan.record[0]   = Tensor(ple_scratch.record.p, DType::BF16, {channels, tokens});
    plan.runtime[0]  = const_cast<execution::PleRuntime*>(&ple_capture_runtime);
    plan.lanes       = 1;
    plan.start_positions[0] = 0;
    plan.valid              = true;
    return plan;
}

void ProgramImpl::prepare_mtp_scratch() {
    const auto& text = parameters.model.config().text;
    if (!parameters.mtp.has_value()) { return; }
    const std::int32_t hidden  = static_cast<std::int32_t>(text.hidden_size);
    const std::int32_t wide    = static_cast<std::int32_t>(text.residual_width());
    const std::int32_t max_round =
        static_cast<std::int32_t>(std::max({std::uint32_t{1}, prefill_chunk, verify_window + 1U,
                                            draft_window + 1U}));
    const std::size_t wide_bytes  = static_cast<std::size_t>(wide) * max_round * 2;
    const std::size_t state_bytes = wide_bytes;
    const std::size_t embed_bytes = static_cast<std::size_t>(hidden) * max_round * 2;
    mtp_wide_storage  = DeviceBuffer(wide_bytes);
    mtp_state_storage = DeviceBuffer(state_bytes);
    mtp_embed_storage = DeviceBuffer(embed_bytes);
    mtp_scratch = execution::MtpScratch{mtp_wide_storage.p, mtp_wide_storage.bytes,
                                        mtp_state_storage.p, mtp_state_storage.bytes,
                                        mtp_embed_storage.p, mtp_embed_storage.bytes};
}

void ProgramImpl::prepare_sparse_scratch() {
    const auto& text = parameters.model.config().text;
    if (!text.qsa.has_value()) { return; }
    const std::int32_t ratio  = static_cast<std::int32_t>(text.qsa->group_size);
    const std::int32_t budget = static_cast<std::int32_t>(text.qsa->budget);
    const std::int32_t rows   = budget + ratio - 1;
    // A decode or verify round appends at most the widest verify window.
    const std::int32_t tokens = std::max<std::int32_t>(1, static_cast<std::int32_t>(verify_window) + 1);
    const std::int32_t heads  = static_cast<std::int32_t>(text.qsa->kv_heads);
    const std::int32_t dim    = static_cast<std::int32_t>(text.qsa->head_dim);
    const std::size_t bytes   = ops::sparse_attention_scratch_bytes(rows, tokens, heads, dim);
    if (bytes == 0) { return; }
    sparse_scratch_storage = DeviceBuffer(bytes);
    sparse_scratch = ops::SparseAttentionScratch{
        static_cast<float*>(sparse_scratch_storage.p), sparse_scratch_storage.bytes};
}

void ProgramImpl::prepare_graphs() {
    if (!use_cuda_graph) { return; }
    nvtx::ScopedRange prepare_range(nvtx::Name::CudaGraphPrepare, nvtx::Category::Graph);

    std::array<StateImageHandle, kMaximumConcurrency> capture_states{};
    for (std::uint32_t row = 0; row < max_concurrency; ++row) {
        std::optional<StateImageHandle> state = state_store->reserve_reset(device.stream);
        if (!state) { throw std::bad_alloc(); }
        capture_states[row] = *state;
    }
    const auto capture_state_slot = [&](std::uint32_t row) {
        return state_store->physical_slot(capture_states.at(row));
    };

    std::vector<KVAddressSpaceHandle> text_capture_allocations;
    std::vector<KVAddressSpaceHandle> mtp_capture_allocations;
    std::vector<KVAddressSpaceHandle> dflash_capture_allocations;
    const auto reserve_capture_rows = [&](qwen4_moe::PagedKVCache& cache,
                                          KVAddressSpaceStore& addresses,
                                          std::vector<KVAddressSpaceHandle>& allocations,
                                          const char* label) {
        DeviceKVPagePool& pool       = cache.page_pool();
        KVExecutionTablePool& tables = cache.execution_tables();
        if (pool.capacity_pages() < max_concurrency) {
            throw std::invalid_argument(std::string(label) +
                                        " cannot provide one Paged KV page per concurrent request");
        }
        allocations.reserve(max_concurrency);
        for (std::uint32_t row = 0; row < max_concurrency; ++row) {
            std::optional<KVAddressSpaceHandle> allocation =
                addresses.create_active(1, static_cast<std::int32_t>(row));
            if (!allocation) { throw std::bad_alloc(); }
            allocations.push_back(*allocation);
            addresses.ensure_mapped_to_tokens(*allocation, 1, device.stream);

            // Capture profiles exercise arbitrary context envelopes. Repeating each row's private
            // page across its temporary table keeps every dummy read/write address valid without
            // reserving C full contexts solely for graph construction.
            tables.publish_repeated(addresses.execution_row(*allocation).handle(),
                                    addresses.physical_page(*allocation, 0),
                                    tables.logical_page_capacity(), device.stream);
        }
    };
    reserve_capture_rows(decoder->text_kv, *text_kv_addresses, text_capture_allocations,
                         "target KV cache");
    if (speculative_backend == SpeculativeBackend::Mtp) {
        reserve_capture_rows(*decoder->mtp_cache(), *backend_kv_addresses, mtp_capture_allocations,
                             "MTP KV cache");
    } else if (dflash && dflash->full) {
        reserve_capture_rows(*dflash->full, *backend_kv_addresses, dflash_capture_allocations,
                             "DFlash Full KV cache");
    }
    device.synchronize();

    const auto clear_stable_controls = [&] {
        std::vector<Tensor> controls{
            io.token,
            io.pos,
            io.rope_pos,
            io.rope_delta,
        };
        if (io.mtp) {
            controls.push_back(io.mtp->position);
            controls.push_back(io.mtp->draft_tokens);
            controls.push_back(io.mtp->target_input_ids);
            controls.push_back(io.mtp->target_positions);
        }
        if (io.dflash_prefill) { controls.push_back(io.dflash_prefill->produced_count); }
        for (const Tensor& tensor : controls) {
            CUDA_CHECK(cudaMemsetAsync(tensor.data, 0, tensor.bytes(), device.stream));
        }
    };
    const auto zero_capture_pages =
        [&](qwen4_moe::PagedKVCache& cache, const KVAddressSpaceStore& addresses,
            const std::vector<KVAddressSpaceHandle>& allocations, std::uint32_t batch_size) {
            std::vector<DeviceKVPageHandle> pages;
            pages.reserve(batch_size);
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                pages.push_back(addresses.physical_page(allocations[row], 0));
            }
            cache.page_pool().zero_pages(pages, device.stream);
        };
    const auto prepare_representative = [&](std::uint32_t frontier, std::uint32_t batch_size) {
        if (batch_size == 0 || batch_size > max_concurrency) {
            throw std::logic_error("CUDA Graph representative batch is invalid");
        }
        work.reset();
        clear_stable_controls();
        zero_capture_pages(decoder->text_kv, *text_kv_addresses, text_capture_allocations,
                           batch_size);
        if (decoder->mtp_cache() != nullptr) {
            zero_capture_pages(*decoder->mtp_cache(), *backend_kv_addresses,
                               mtp_capture_allocations, batch_size);
        }
        if (dflash && dflash->full) {
            zero_capture_pages(*dflash->full, *backend_kv_addresses, dflash_capture_allocations,
                               batch_size);
        }
        for (std::uint32_t row = 0; row < batch_size; ++row) {
            state_images->zero_slot(capture_state_slot(row), device.stream);
            if (dflash) {
                const Tensor pending =
                    dflash->pending_features.slice(2, static_cast<std::int32_t>(row), 1);
                CUDA_CHECK(cudaMemsetAsync(pending.data, 0, pending.bytes(), device.stream));
            }
        }
        set_device_i32(io.pos, checked_i32(frontier, "graph representative position"));
        set_device_i32(io.rope_pos, checked_i32(frontier, "graph representative rope position"));
        if (io.mtp) {
            set_device_i32(io.mtp->position,
                           checked_i32(frontier, "graph representative MTP position"));
        }
        if (io.dflash_decode) {
            *dflash_host_ingress       = {};
            *dflash_host_egress        = {};
            const std::uint32_t extent = std::min(draft_window, capacity - frontier - 1U);
            const std::uint32_t width  = draft_window + 1U;
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                dflash_host_ingress->anchors[row] = 0;
                dflash_host_ingress->execution_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash frontier");
                dflash_host_ingress->context_frontiers[row] =
                    checked_i32(frontier, "graph representative DFlash context frontier");
                dflash_host_ingress->proposal_valid_columns[row] = static_cast<std::int32_t>(width);
                dflash_host_ingress->proposal_extents[row] = static_cast<std::int32_t>(extent);
                dflash_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                for (std::uint32_t column = 0; column < width; ++column) {
                    dflash_host_ingress->target_rope_positions[row * width + column] =
                        checked_i32(frontier + std::min(column, extent),
                                    "graph representative DFlash target RoPE position");
                }
                dflash_host_ingress->text_kv_table_rows[row]      = static_cast<std::int32_t>(row);
                dflash_host_ingress->dflash_kv_table_rows[row]    = static_cast<std::int32_t>(row);
                dflash_host_ingress->active_lanes[row]            = static_cast<std::int32_t>(row);
                dflash_host_ingress->state_source_slots[row]      = capture_state_slot(row);
                dflash_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                dflash_host_ingress->sampling[row]                = {};
            }
        }
        if (io.mtp_decode) {
            *mtp_host_ingress          = {};
            *mtp_host_egress           = {};
            // Representative rounds use the MTP-only width K+1 (the verify drafts are the
            // proposal), packed with the same exact strides as decode_mtp_batch.
            const std::uint32_t extent = std::min(draft_window, capacity - frontier - 1U);
            const std::uint32_t width  = draft_window + 1U;
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                mtp_host_ingress->anchors[row] = 0;
                mtp_host_ingress->base_frontiers[row] =
                    checked_i32(frontier, "graph representative MTP frontier");
                mtp_host_ingress->remaining_budgets[row] =
                    checked_i32(capacity, "graph representative MTP budget");
                mtp_host_ingress->current_extents[row] = static_cast<std::int32_t>(extent);
                mtp_host_ingress->target_valid_columns[row] =
                    static_cast<std::int32_t>(extent + 1U);
                for (std::uint32_t step = 0; step < draft_window; ++step) {
                    mtp_host_ingress->current_drafts[row * draft_window + step] = 0;
                }
                for (std::uint32_t column = 0; column < width; ++column) {
                    mtp_host_ingress->target_rope_positions[row * width + column] =
                        checked_i32(frontier + std::min(column, extent),
                                    "graph representative MTP RoPE position");
                }
                mtp_host_ingress->text_kv_table_rows[row]      = static_cast<std::int32_t>(row);
                mtp_host_ingress->mtp_kv_table_rows[row]       = static_cast<std::int32_t>(row);
                mtp_host_ingress->state_source_slots[row]      = capture_state_slot(row);
                mtp_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                mtp_host_ingress->rope_deltas[row]             = 0;
                mtp_host_ingress->sampling[row]                = {};
            }
        }
        if (io.ordinary) {
            *ordinary_host_ingress = {};
            *ordinary_host_egress  = {};
            for (std::uint32_t row = 0; row < batch_size; ++row) {
                ordinary_host_ingress->tokens[row] = 0;
                ordinary_host_ingress->cache_positions[row] =
                    checked_i32(frontier, "graph representative ordinary position");
                ordinary_host_ingress->rope_positions[row] =
                    checked_i32(frontier, "graph representative ordinary RoPE position");
                ordinary_host_ingress->text_kv_table_rows[row] = static_cast<std::int32_t>(row);
                ordinary_host_ingress->state_source_slots[row] = capture_state_slot(row);
                ordinary_host_ingress->state_destination_slots[row] = capture_state_slot(row);
                ordinary_host_ingress->sampling[row]                = {};
            }
        }
    };
    const auto execution_core = [&] {
        return execution::ExecutionCore{device,
                                        parameters,
                                        work,
                                        state_images->linear(),
                                        replay_records ? &*replay_records : nullptr,
                                        io,
                                        prefill_hidden,
                                        prefill_chunk,
                                        proposal_head,
                                        &mtp_scratch,
                                        &sparse_scratch};
    };

    if (speculative_backend == SpeculativeBackend::None) {
        const auto ordinary_profiles = ordinary_graph_profiles(capacity);
        validate_graph_profiles(ordinary_profiles, capacity - 1, "ordinary");
        const std::uint32_t ordinary_batch_limit = max_concurrency;
        execution::OrdinaryBatchContext ordinary_state{
            execution_core(),      decoder->text_kv,
            *io.ordinary,          *ordinary_host_ingress,
            *ordinary_host_egress, state_images->continuation_hidden_store(),
            capture_ple_plan(1)};
        const GraphExecutionProfile code_warm = ordinary_profiles.front();
        prepare_representative(code_warm.min, 1);
        device.synchronize();
        execution::ordinary_decode_batch(ordinary_state, 1, {code_warm.min + 1, code_warm.max + 1},
                                         nullptr);
        device.synchronize();

        ordinary_graphs.profiles.reserve(ordinary_profiles.size() * ordinary_batch_limit);
        for (std::uint32_t batch_size = 1; batch_size <= ordinary_batch_limit; ++batch_size) {
            for (const GraphExecutionProfile planned : ordinary_profiles) {
                ordinary_graphs.profiles.emplace_back();
                DecodeGraphProfile& profile    = ordinary_graphs.profiles.back();
                profile.batch_size             = batch_size;
                profile.min_execution_frontier = planned.min;
                profile.max_execution_frontier = planned.max;
                profile.topology_class =
                    planned.topology_class * ordinary_batch_limit + (batch_size - 1U);
                const ops::CausalAttentionExecutionEnvelope envelope{planned.min + 1,
                                                                     planned.max + 1};
                execution::capture_ordinary_decode_batch(ordinary_state,
                                                         static_cast<std::int32_t>(batch_size),
                                                         envelope, profile.definition);
            }
        }
    }

    if (speculative_backend == SpeculativeBackend::Mtp) {
        const auto planned_profiles = mtp_graph_profiles(capacity, draft_window);
        validate_graph_profiles(planned_profiles, capacity - 1, "MTP");
        execution::MtpBatchContext mtp_state{execution_core(),
                                             decoder->text_kv,
                                             *decoder->mtp_cache(),
                                             *io.mtp_decode,
                                             *mtp_host_ingress,
                                             *mtp_host_egress,
                                             state_images->continuation_hidden_store(),
                                             capture_ple_plan(static_cast<std::int32_t>(
                                                 draft_window + 1U))};
        const GraphExecutionProfile code_warm = planned_profiles.front();
        mtp_state.execution.replay_records = round_replay_records(draft_window + 1U);
        prepare_representative(code_warm.min, 1);
        device.synchronize();
        execution::mtp_decode_batch(
            mtp_state, 1, draft_window + 1U, draft_window,
            mtp_causal_attention_envelopes(code_warm.max, draft_window, draft_window, capacity),
            nullptr);
        device.synchronize();

        // One family per round width: K+1 for MTP-only rounds and, with n-gram drafts, V+1. A
        // separate family keeps each width's executable installed across alternating rounds.
        const auto capture_family = [&](DecodeGraphFamily& family, std::uint32_t verify_drafts) {
            mtp_state.execution.replay_records = round_replay_records(verify_drafts + 1U);
            family.profiles.reserve(planned_profiles.size() * max_concurrency);
            for (std::uint32_t batch_size = 1; batch_size <= max_concurrency; ++batch_size) {
                const auto batch_profiles =
                    verify_drafts == draft_window
                        ? planned_profiles
                        : mtp_wide_graph_profiles(capacity, draft_window, verify_drafts,
                                                  batch_size, text_attention_geometry(parameters),
                                                  kv_storage);
                validate_graph_profiles(batch_profiles, capacity - 1, "MTP wide");
                for (const GraphExecutionProfile planned : batch_profiles) {
                    family.profiles.emplace_back();
                    DecodeGraphProfile& profile    = family.profiles.back();
                    profile.batch_size             = batch_size;
                    profile.min_execution_frontier = planned.min;
                    profile.max_execution_frontier = planned.max;
                    profile.topology_class =
                        planned.topology_class * max_concurrency + (batch_size - 1U);
                    execution::capture_mtp_decode_batch(
                        mtp_state, static_cast<std::int32_t>(batch_size), verify_drafts + 1U,
                        draft_window,
                        mtp_causal_attention_envelopes(planned.max, verify_drafts, draft_window,
                                                       capacity),
                        profile.definition);
                }
            }
        };
        capture_family(mtp_graphs, draft_window);
        if (verify_window > draft_window) {
            // Load the wide routes' modules before capturing them.
            // A wide round verifies `verify_window` drafts, so it injects one n-gram embedding column
            // per verified column - `verify_window + 1` of them. The plan staged above describes the
            // narrow family's width, so restage here: both the warm-up below and every wide capture
            // read this plan, and a narrower one throws "the round has no staged n-gram embedding".
            mtp_state.ple_plan = capture_ple_plan(static_cast<std::int32_t>(verify_window + 1U));
            mtp_state.execution.replay_records = round_replay_records(verify_window + 1U);
            prepare_representative(code_warm.min, 1);
            device.synchronize();
            execution::mtp_decode_batch(
                mtp_state, 1, verify_window + 1U, draft_window,
                mtp_causal_attention_envelopes(code_warm.max, verify_window, draft_window,
                                               capacity),
                nullptr);
            device.synchronize();
            capture_family(mtp_wide_graphs, verify_window);
        }
    }
    if (is_masked_draft_backend(speculative_backend)) {
        const auto batch_one_profiles =
            dflash_graph_profiles(speculative_backend, capacity, draft_window, 1);
        validate_graph_profiles(batch_one_profiles, capacity - 1, "DFlash");
        execution::DFlashBatchContext dflash_state{execution_core(),
                                                   decoder->text_kv,
                                                   *dflash,
                                                   *io.dflash_decode,
                                                   *dflash_host_ingress,
                                                   *dflash_host_egress,
                                                   state_images->continuation_hidden_store()};
        const GraphExecutionProfile code_warm = batch_one_profiles.front();
        const ops::CausalAttentionExecutionEnvelope code_warm_target{
            1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                   capacity, static_cast<std::uint64_t>(code_warm.max) + draft_window + 1ULL))};
        prepare_representative(code_warm.min, 1);
        device.synchronize();
        execution::dflash_decode_batch(dflash_state, 1, draft_window,
                                       dflash_envelopes(code_warm.min, code_warm.max, draft_window),
                                       code_warm_target, nullptr);
        device.synchronize();

        dflash_graphs.profiles.reserve(batch_one_profiles.size() * max_concurrency);
        for (std::uint32_t batch_size = 1; batch_size <= max_concurrency; ++batch_size) {
            const auto planned_profiles = batch_size == 1
                                              ? batch_one_profiles
                                              : dflash_graph_profiles(speculative_backend, capacity,
                                                                      draft_window, batch_size);
            validate_graph_profiles(planned_profiles, capacity - 1, "DFlash");
            for (const GraphExecutionProfile planned : planned_profiles) {
                dflash_graphs.profiles.emplace_back();
                DecodeGraphProfile& profile    = dflash_graphs.profiles.back();
                profile.batch_size             = batch_size;
                profile.min_execution_frontier = planned.min;
                profile.max_execution_frontier = planned.max;
                profile.topology_class =
                    planned.topology_class * max_concurrency + (batch_size - 1U);
                const ops::CausalAttentionExecutionEnvelope target_envelope{
                    1,
                    static_cast<std::uint32_t>(std::min<std::uint64_t>(
                        capacity, static_cast<std::uint64_t>(planned.max) + draft_window + 1ULL))};

                execution::capture_dflash_decode_batch(
                    dflash_state, static_cast<std::int32_t>(batch_size), draft_window,
                    dflash_envelopes(planned.min, planned.max, draft_window), target_envelope,
                    profile.definition);
            }
        }
    }

    if (!ordinary_graphs.profiles.empty()) {
        instantiate_graph_family(ordinary_graphs, "ordinary", device, prepare_representative);
    }
    if (speculative_backend == SpeculativeBackend::Mtp) {
        instantiate_graph_family(mtp_graphs, "MTP", device, prepare_representative);
        if (!mtp_wide_graphs.profiles.empty()) {
            instantiate_graph_family(mtp_wide_graphs, "MTP wide", device, prepare_representative);
        }
    }
    if (is_masked_draft_backend(speculative_backend)) {
        instantiate_graph_family(dflash_graphs, "DFlash", device, prepare_representative);
    }

    clear_stable_controls();
    state_images->zero_all(device.stream);
    if (dflash) {
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_features.data, 0,
                                   dflash->prefill_features.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->prefill_positions.data, 0,
                                   dflash->prefill_positions.bytes(), device.stream));
        CUDA_CHECK(cudaMemsetAsync(dflash->pending_features.data, 0,
                                   dflash->pending_features.bytes(), device.stream));
    }
    CUDA_CHECK(cudaMemsetAsync(token_counts.data, 0, token_counts.bytes(), device.stream));
    device.synchronize();
    for (std::uint32_t row = 0; row < max_concurrency; ++row) {
        if (!state_store->release(capture_states[row])) {
            throw std::logic_error("CUDA Graph capture StateImage could not be released");
        }
    }

    const auto release_capture_rows = [](KVAddressSpaceStore& addresses,
                                         std::vector<KVAddressSpaceHandle>& allocations) {
        for (const KVAddressSpaceHandle allocation : allocations) {
            addresses.deactivate(allocation);
            if (!addresses.release(allocation)) {
                throw std::logic_error("CUDA Graph capture KV address space could not be released");
            }
        }
        allocations.clear();
    };
    if (!dflash_capture_allocations.empty()) {
        release_capture_rows(*backend_kv_addresses, dflash_capture_allocations);
    }
    if (!mtp_capture_allocations.empty()) {
        release_capture_rows(*backend_kv_addresses, mtp_capture_allocations);
    }
    release_capture_rows(*text_kv_addresses, text_capture_allocations);
}


} // namespace ninfer::models::qwen4_moe::detail
