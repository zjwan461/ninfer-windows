#pragma once
#include "models/qwen4_moe/frontend/frontend.h"
#include "models/qwen4_moe/program/program.h"

namespace ninfer::models::qwen4_moe {

// The common request controller is instantiated once for this concrete model implementation.
struct RuntimeTypes {
    using Frontend                   = qwen4_moe::Frontend;
    using PreparedPrompt             = qwen4_moe::PreparedPrompt;
    using OutputSession              = qwen4_moe::OutputSession;
    using PublishedOutput            = qwen4_moe::PublishedOutput;
    using SequencePlanner            = qwen4_moe::SequencePlanner;
    using SequencePlan               = qwen4_moe::SequencePlan;
    using RequestBasePlan            = qwen4_moe::RequestBasePlan;
    using AdmissionCandidate         = qwen4_moe::AdmissionCandidate;
    using ResourcePlan               = qwen4_moe::ResourcePlan;
    using PersistentBackfillProof    = qwen4_moe::PersistentBackfillProof;
    using SequenceHandle             = qwen4_moe::SequenceHandle;
    using ContinuationHandle         = qwen4_moe::ContinuationHandle;
    using SharedPrefixHandle         = qwen4_moe::SharedPrefixHandle;
    using CaptureOffer               = qwen4_moe::CaptureOffer;
    using CacheSessionKey            = qwen4_moe::PreparedSessionKey;
    using ContinuationSummary        = qwen4_moe::ContinuationSummary;
    using SharedPrefixSummary        = qwen4_moe::SharedPrefixSummary;
    using PressurePlanningSession    = qwen4_moe::PressurePlanningSession;
    using PressureTargetHandle       = qwen4_moe::PressureTargetHandle;
    using AssessedPressureTarget     = qwen4_moe::AssessedPressureTarget;
    using CapturePressurePlan        = qwen4_moe::CapturePressurePlan;
    using MaterializationResult      = qwen4_moe::MaterializationResult;
    using ContextTransactionProgress = qwen4_moe::ContextTransactionProgress;
    using CaptureAssessment          = qwen4_moe::CaptureAssessment;
    using ActiveCaptureResult        = qwen4_moe::ActiveCaptureResult;
    using PendingBatch               = qwen4_moe::PendingBatch;
    using StartResult                = qwen4_moe::StartResult;
    using PrefillProgress            = qwen4_moe::PrefillProgress;
    using CommitResult               = qwen4_moe::CommitResult;
    using DiscardResult              = qwen4_moe::DiscardResult;
    using FinishResult               = qwen4_moe::FinishResult;
    using AbortResult                = qwen4_moe::AbortResult;
    using ReleaseResult              = qwen4_moe::ReleaseResult;
    using RetainedSessionSnapshot   = qwen4_moe::RetainedSessionSnapshot;
    using SessionSnapshotTraffic    = qwen4_moe::SessionSnapshotTraffic;
    using Program                    = qwen4_moe::Program;
};

} // namespace ninfer::models::qwen4_moe
