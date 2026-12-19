// include/strata/core/arch_defaults.hpp - per-device default switch tables for the engine.
//
// The *_cuda / apply_*_cuda tables set the Linux CUDA engine's default switches (parallel-request stack, GDN
// tensor-core scan).  prompt_f16_resolve and arena_skip_thp_request are inline helpers consumed by gemm.cu and
// pinned.cu without linking this translation unit.  gfx12_prefill_share_default is an AMD-GPU default, retained
// for now and removed by a later hardware-pruning pass.
#pragma once

#include "strata/kernels/gfx_arch.hpp"

#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// AMD-Q (owner decision 10-31): the CPU prefill share (prefill.cpp, STRATA_PREFILL_CPU_SHARE) is armed by default for single-card serve on gfx12
/// (R9700 / RX 9070 / RX 9060, gfx1200 / gfx1201), with the CUDA change's limit (share_rules::default_share_limit: staged chunks up to 3,072 tokens).
/// Measured on an R9700 (p620, IQ3_S, 13,325 of 24,576 experts resident, 30 pool workers): prompt 500 +18.3%, 1K +30.6%, 2K -0.19%, 4K and 8K unchanged;
/// first-token KL 0.022 at 1K, top-1 29 of 29.  Pure architecture rule: false for gfx11 (Strix Halo gfx1151, 780M gfx1103, RX 7000), every other
/// family and a CUDA build; STRATA_GFX12_DEFAULTS=0 and STRATA_DEFAULTS=026 (`defaults026`) turn it off, and STRATA_PREFILL_CPU_SHARE=0 / auto /
/// a number still decide before it.  The caller adds the single-card, no-batch-slot and "experts are missing" conditions.
bool gfx12_prefill_share_default(const char* gcn_arch, bool defaults026);
bool gfx12_prefill_share_default(const char* gcn_arch);

/// The 16-bit prompt GEMMs FP16 in and out (STRATA_HIP_PROMPT_F16, gemm.cu prompt_f16()): `env` is the variable's text (nullptr = unset).  "1" = on, any other set
/// value = off (the way back); unset = the device rule: on for a Radeon 780M (gfx1103, integrated, Linux) and, #5151, for a discrete RX 6000 card (gfx1030 /
/// gfx1031 / gfx1032, Linux and Windows: rocBLAS has tuned kernels for FP16 in / FP16 out only there); off everywhere else (gfx11 and gfx12 cards, the integrated
/// gfx103x APUs, every other part).  RX 6700 XT (gfx1031, ROCm 10.1, IQ2_XS, 16 prompts of 2K, 64 forced tokens, truth = the exact FP32 products): KL to the truth
/// 0.00549 against the old default's 0.00621 (ratio 0.883 [0.829, 0.948]; first token 1.010 [0.672, 1.941]), prompts 11-14 % faster; 8K not measured.
/// STRATA_HIP_PROMPT_F16=0 keeps the old route.  Inline: src/prefill/gemm.cu uses it without linking arch_defaults.cpp.
inline bool prompt_f16_resolve(const char* env, const char* gcn_arch, bool integrated, bool windows) {
    if (env != nullptr) return env[0] == '1';
    if (integrated) return !windows && strata::kernels::gfx_arch_is(gcn_arch, "gfx1103");
    return strata::kernels::gfx_arch_is(gcn_arch, "gfx1030") || strata::kernels::gfx_arch_is(gcn_arch, "gfx1031") ||
           strata::kernels::gfx_arch_is(gcn_arch, "gfx1032");
}
/// Whether the expert arena skips its MADV_HUGEPAGE request: `no_arena_thp` is STRATA_NO_ARENA_THP (nullptr when unset): "0" asks for the huge
/// pages, any other value skips the request; unset leaves it to `igpu_rule` (the device's arena-THP rule, set by the engine).  `thp_always`: the
/// kernel's THP mode is "always" (the request would add nothing, #771).  Inline: src/core/pinned.cu (strata_core) uses it without
/// linking arch_defaults.cpp.
inline bool arena_skip_thp_request(const char* no_arena_thp, bool thp_always, bool igpu_rule) {
    if (no_arena_thp != nullptr) return no_arena_thp[0] != '0' || thp_always;   // the user's own value: 0 = ask for them, else skip
    return thp_always || igpu_rule;
}

/// The same nine switches for Linux CUDA (the Qwen engine of generate.cpp) with 2 or more batch slots: what serve/server.py's
/// PARALLEL_STACK_ENV set for a managed start, now the engine's own so a plain start is the same.  QUAL-PAR: bit-exact against the plain
/// slots (greedy identity at c=1, first-token KL 0).  `linux_cuda` is false on HIP, Windows, Metal and SYCL builds (empty then).  Each
/// switch keeps =0 as its off switch; a value the user set is kept.  Silent: the launcher printed nothing for these either.
std::vector<std::pair<std::string, std::string>> parallel_default_env_cuda(bool linux_cuda, int batch_slots);

/// Sets `parallel_default_env_cuda` in this process's environment where the user has not set the variable; returns the names it set.
/// Call once, before any engine code reads its switches.
std::vector<std::string> apply_parallel_defaults_cuda(bool linux_cuda, int batch_slots);

/// The tensor-core GDN prompt scan and the one-pass conv (QUAL-GDN, l620: prompt +4.4% at 4K, +5.5% at 16K, +5.7% at 32K; first-token KL mean
/// 0.0019, max 0.0125; owner yes 2026-11-07): STRATA_GDN_TC=1 and STRATA_GDN_CONVL2=2 on Linux CUDA, what serve/server.py's GDN_STACK_CUDA set.
/// The engine still gates the scan at run time (compute capability 8 or more, one SM per value head, shared memory) and falls back to the old
/// kernels.  Empty when `linux_cuda` is false (HIP, Windows, Metal, SYCL).  =0 turns each off; a value the user set is kept.  Silent.
std::vector<std::pair<std::string, std::string>> gdn_default_env_cuda(bool linux_cuda);
std::vector<std::string> apply_gdn_defaults_cuda(bool linux_cuda);

}  // namespace strata::core
