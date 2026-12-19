// src/core/arch_defaults.cpp - see include/strata/core/arch_defaults.hpp.
#include "strata/core/arch_defaults.hpp"
#include "strata/core/defaults_026.hpp"

#include "strata/kernels/gfx_arch.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

bool gfx12_prefill_share_default(const char* gcn_arch, bool defaults026) {
    if (defaults026 || !strata::kernels::gfx_arch_is_gfx12(gcn_arch)) return false;
    const char* off12 = std::getenv("STRATA_GFX12_DEFAULTS");
    return !(off12 != nullptr && off12[0] == '0');
}

bool gfx12_prefill_share_default(const char* gcn_arch) {
    return gfx12_prefill_share_default(gcn_arch, strata::qwen_defaults_026());
}

static void set_default(const std::pair<std::string, std::string>& kv) {
#if defined(_WIN32)
    _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
    setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
}

static std::vector<std::pair<std::string, std::string>> parallel_stack_table() {
    return {
        {"STRATA_CKPT_POOL", "1"},
        {"STRATA_CKPT_POOL_READY", "4"},
        {"STRATA_SLOT_CKPT_MOVE", "1"},
        {"STRATA_SLOT_COPY_DIRECT", "1"},
        {"STRATA_SLOT_COPY_BATCHSYNC", "1"},
        {"STRATA_BATCH_GDN_GROUPS", "1"},
        {"STRATA_BATCH_ATTN_ROWS", "1"},
        {"STRATA_BATCH_SELF_COMMIT", "1"},
        {"STRATA_QSA_SLOTS", "1"},
    };
}

std::vector<std::pair<std::string, std::string>> parallel_default_env_cuda(bool linux_cuda, int batch_slots) {
    if (!linux_cuda || batch_slots < 2) return {};
    return parallel_stack_table();
}

std::vector<std::string> apply_parallel_defaults_cuda(bool linux_cuda, int batch_slots) {
    std::vector<std::string> set;
    for (const auto& kv : parallel_default_env_cuda(linux_cuda, batch_slots)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, =0 included
        set_default(kv);
        set.push_back(kv.first);
    }
    return set;
}

std::vector<std::pair<std::string, std::string>> gdn_default_env_cuda(bool linux_cuda) {
    if (!linux_cuda) return {};
    return {{"STRATA_GDN_TC", "1"}, {"STRATA_GDN_CONVL2", "2"}};
}

std::vector<std::string> apply_gdn_defaults_cuda(bool linux_cuda) {
    std::vector<std::string> set;
    for (const auto& kv : gdn_default_env_cuda(linux_cuda)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, =0 included
        set_default(kv);
        set.push_back(kv.first);
    }
    return set;
}

}  // namespace strata::core
