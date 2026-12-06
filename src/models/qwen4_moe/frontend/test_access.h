#pragma once

#include "models/qwen4_moe/frontend/frontend.h"
#include "models/qwen4_moe/frontend/resources.h"
#include "models/qwen4_moe/frontend/prepared_prompt.h"

namespace ninfer::models::qwen4_moe {

class FrontendTestAccess {
public:
    [[nodiscard]] static const PreparedPromptData& inspect(const PreparedPrompt& prompt);
};

} // namespace ninfer::models::qwen4_moe
