#pragma once

#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/runtime_types.h"
#include "models/qwen4_moe/execution/parameters.h"
#include "models/qwen4_moe/model.h"
#include "models/qwen4_moe/load.h"
#include "models/qwen4_moe/program/runtime_types.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/kv_capacity.h"

#include <memory>
#include <string>
#include <variant>

namespace ninfer::runtime {

[[nodiscard]] EngineOptions normalize_engine_options(EngineOptions options);

// Per-architecture policy. The request controller is instantiated per concrete model
// implementation, so one resident Engine names exactly one of these and the cores consume the
// model's own contract types through `ModelContract`.
struct Qwen3_5Runtime {
    using Model      = models::qwen3_5::Model;
    using Parameters = models::qwen3_5::execution::Parameters;
    using Contract   = models::qwen3_5::RuntimeTypes;
    using Frontend   = models::qwen3_5::Frontend;
    using Program    = models::qwen3_5::Program;

    static auto plan(const artifact::Reader& reader, const EngineOptions& options) {
        return models::qwen3_5::plan_load(reader, models::load_options(options));
    }
    template <class Plan>
    static std::unique_ptr<Model> materialize(Plan&& plan, DeviceContext& device,
                                              const StartupObserver* observer) {
        return models::qwen3_5::materialize_model(std::forward<Plan>(plan), device, observer);
    }
    static Frontend make_frontend(const Model& model, const EngineOptions& options);
    static std::string prefill_signature(const Model& model);
    static auto make_planner(const Parameters& parameters, DeviceContext& device,
                             const EngineOptions& options) {
        return models::qwen3_5::make_sequence_planner(parameters, device, options);
    }
    template <class Sequence>
    static std::unique_ptr<Program> create_program(const Parameters& parameters, Sequence&& plan,
                                                   DeviceContext& device,
                                                   const StartupObserver& observer) {
        return models::qwen3_5::create_program(parameters, std::forward<Sequence>(plan), device,
                                              observer);
    }
};

struct Qwen4MoeRuntime {
    using Model      = models::qwen4_moe::Model;
    using Parameters = models::qwen4_moe::execution::Parameters;
    using Contract   = models::qwen4_moe::RuntimeTypes;
    using Frontend   = models::qwen4_moe::Frontend;
    using Program    = models::qwen4_moe::Program;

    static auto plan(const artifact::Reader& reader, const EngineOptions& options) {
        return models::qwen4_moe::plan_load(reader, models::load_options(options));
    }
    template <class Plan>
    static std::unique_ptr<Model> materialize(Plan&& plan, DeviceContext& device,
                                              const StartupObserver* observer) {
        return models::qwen4_moe::materialize_model(std::forward<Plan>(plan), device, observer);
    }
    static Frontend make_frontend(const Model& model, const EngineOptions& options);
    static std::string prefill_signature(const Model& model);
    static auto make_planner(const Parameters& parameters, DeviceContext& device,
                             const EngineOptions& options) {
        return models::qwen4_moe::make_sequence_planner(parameters, device, options);
    }
    template <class Sequence>
    static std::unique_ptr<Program> create_program(const Parameters& parameters, Sequence&& plan,
                                                   DeviceContext& device,
                                                   const StartupObserver& observer) {
        return models::qwen4_moe::create_program(parameters, std::forward<Sequence>(plan), device,
                                                observer);
    }
};

template <class Runtime>
struct BasicModelInstance {
    using ModelContract = typename Runtime::Contract;

    std::unique_ptr<typename Runtime::Model> model;
    const typename Runtime::Parameters parameters;
    typename Runtime::Frontend frontend;
    KvCapacityResolution kv_capacity_resolution;
    const std::uint32_t capacity;
    std::unique_ptr<typename Runtime::Program> program;

    BasicModelInstance(std::unique_ptr<typename Runtime::Model> source,
                       const EngineOptions& options)
        : model(std::move(source)), parameters(*model),
          frontend(Runtime::make_frontend(*model, options)), capacity(options.max_context) {}
    ~BasicModelInstance()                                        = default;
    BasicModelInstance(const BasicModelInstance&)                = delete;
    BasicModelInstance& operator=(const BasicModelInstance&)     = delete;
};

using ModelInstance    = BasicModelInstance<Qwen3_5Runtime>;
using Qwen4MoeInstance = BasicModelInstance<Qwen4MoeRuntime>;

using InstanceVariant =
    std::variant<std::unique_ptr<ModelInstance>, std::unique_ptr<Qwen4MoeInstance>>;

struct ConstructedModel {
    InstanceVariant instance;
    LoadSummary load;
    ContextMachineCostModel context_cost;
};

[[nodiscard]] ConstructedModel construct_model(const EngineOptions& options, DeviceContext& device);

} // namespace ninfer::runtime