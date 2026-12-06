// src/kernels/loop_adapter_gpu_test.cu - CUDA tests for the gated_workspace loop adapter: delta_rms_match (sidecar mode
// "gated_workspace_rms") and sparse cross-pass mixers, against a double-precision host reference of the Looped-Qwen v3
// math (vllm_looped_qwen38 HCPreFoldedWorkspaceEntry / HCPreFoldedCrossPassMixer).  Both the small-batch kernels
// (n_tok < 8) and the cuBLAS path (n_tok >= 8, chunked at 256) run.  Needs a CUDA device; exits 77 (skip) without one.
#include "strata/kernels/loop_adapter.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(cond)) {                                                                               \
            ++g_failed;                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
        }                                                                                            \
    } while (0)

constexpr int kEmbd = 64;
constexpr int kHc = 4;
constexpr int kHcDim = kEmbd * kHc;
constexpr int kLayers = 8;
constexpr int kCoreStart = 2;
constexpr int kCoreEnd = 6;
constexpr int kCoreLen = kCoreEnd - kCoreStart;
constexpr int kRank = 8;
constexpr int kSlots = 7;
constexpr int kPasses = 3;
constexpr int kTMax = 3;
constexpr double kEps = 1e-6;

using Tensors = std::map<std::string, std::pair<std::vector<int64_t>, std::vector<float>>>;

std::vector<float> rnd(std::mt19937& g, size_t n, float scale, float offset = 0.0f) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(n);
    for (float& x : v) x = offset + scale * d(g);
    return v;
}

void write_safetensors(const std::string& path, const Tensors& ts) {
    std::string hdr = "{\"__metadata__\":{\"format\":\"alesha-v3\"}";
    size_t off = 0;
    for (const auto& kv : ts) {
        const size_t bytes = kv.second.second.size() * sizeof(float);
        hdr += ",\"" + kv.first + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < kv.second.first.size(); ++i) hdr += (i ? "," : "") + std::to_string(kv.second.first[i]);
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        off += bytes;
    }
    hdr += "}";
    while (hdr.size() % 8) hdr += ' ';
    std::ofstream f(path, std::ios::binary);
    const uint64_t n = hdr.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(hdr.data(), (std::streamsize) hdr.size());
    for (const auto& kv : ts)
        f.write(reinterpret_cast<const char*>(kv.second.second.data()), (std::streamsize) (kv.second.second.size() * 4));
}

// A synthetic adapter: workspace entry + mixers on `mixer_steps`, no LoRAs.
Tensors make_adapter(std::mt19937& g, const std::vector<int>& mixer_steps) {
    Tensors t;
    t["workspace_entry.norm_s.weight"] = {{kHcDim}, rnd(g, kHcDim, 0.1f, 1.0f)};
    t["workspace_entry.norm_a.weight"] = {{kHcDim}, rnd(g, kHcDim, 0.1f, 1.0f)};
    t["workspace_entry.entry_a"] = {{kRank, 2 * kHcDim}, rnd(g, (size_t) kRank * 2 * kHcDim, 0.05f)};
    t["workspace_entry.entry_b"] = {{kHcDim, kRank}, rnd(g, (size_t) kHcDim * kRank, 0.05f)};
    t["workspace_entry.g_state_base"] = {{kHcDim}, rnd(g, kHcDim, 0.5f)};
    t["workspace_entry.g_mix_base"] = {{kHcDim}, rnd(g, kHcDim, 0.5f)};
    for (const char* k : {"g_state_pass", "g_state_rem", "g_mix_pass", "g_mix_rem"})
        t[std::string("workspace_entry.") + k] = {{kSlots, kHcDim}, rnd(g, (size_t) kSlots * kHcDim, 0.3f)};
    for (int s : mixer_steps) {
        const std::string p = "core_steps." + std::to_string(s) + ".mixer.";
        t[p + "norm.weight"] = {{kHcDim}, rnd(g, kHcDim, 0.1f, 1.0f)};
        t[p + "mix_a"] = {{kRank, kHcDim}, rnd(g, (size_t) kRank * kHcDim, 0.05f)};
        t[p + "mix_b"] = {{kHcDim, kRank}, rnd(g, (size_t) kHcDim * kRank, 0.05f)};
        t[p + "gamma"] = {{kHcDim}, rnd(g, kHcDim, 0.5f)};
        t[p + "delta_kappa"] = {{kHcDim}, rnd(g, kHcDim, 0.2f)};
        for (const char* k : {"gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"})
            t[p + k] = {{kSlots, kHcDim}, rnd(g, (size_t) kSlots * kHcDim, 0.2f)};
    }
    return t;
}

void write_sidecar(const std::string& path, const std::string& mode) {
    std::ofstream f(path);
    f << "{\"mode\":\"" << mode << "\",\"core_start\":" << kCoreStart << ",\"core_end\":" << kCoreEnd
      << ",\"coda_lora_layers\":0,\"lora_alpha\":32.0,\"t_max\":" << kTMax << ",\"per_pass_conditioning\":true}\n";
}

int clamp_slot(int idx) {
    const int cap = std::min(kSlots - 1, std::max(0, kTMax - 2));
    return std::max(0, std::min(idx, cap));
}

// base + pass[clamp(p_idx)] + rem[clamp(rem_idx)], optionally tanh'd
std::vector<double> fold(const Tensors& t, const std::string& base, const std::string& pass, const std::string& rem,
                         int p_idx, bool use_tanh) {
    const auto& b = t.at(base).second;
    const auto& pp = t.at(pass).second;
    const auto& rr = t.at(rem).second;
    const int pi = clamp_slot(p_idx), ri = clamp_slot(kPasses - 2 - p_idx);
    std::vector<double> v(kHcDim);
    for (int j = 0; j < kHcDim; ++j) {
        v[(size_t) j] = (double) b[(size_t) j] + pp[(size_t) pi * kHcDim + j] + rr[(size_t) ri * kHcDim + j];
        if (use_tanh) v[(size_t) j] = std::tanh(v[(size_t) j]);
    }
    return v;
}

double stream_rms(const double* x) {
    double s = 0.0;
    for (int i = 0; i < kEmbd; ++i) s += x[i] * x[i];
    return std::sqrt(s / kEmbd + kEps);
}

std::vector<double> grouped_norm(const std::vector<float>& x, const std::vector<float>& w, int n_tok) {
    std::vector<double> y((size_t) n_tok * kHcDim);
    for (int t = 0; t < n_tok; ++t)
        for (int c = 0; c < kHc; ++c) {
            const size_t base = ((size_t) t * kHc + c) * kEmbd;
            double s = 0.0;
            for (int i = 0; i < kEmbd; ++i) s += (double) x[base + i] * x[base + i];
            const double inv = 1.0 / std::sqrt(s / kEmbd + kEps);
            for (int i = 0; i < kEmbd; ++i) y[base + i] = x[base + i] * inv * w[(size_t) c * kEmbd + i];
        }
    return y;
}

// delta[t] *= rms(ref[t, stream]) / rms(delta[t, stream])
void rms_match(std::vector<double>& delta, const std::vector<float>& ref, int n_tok) {
    std::vector<double> r(kEmbd);
    for (int t = 0; t < n_tok; ++t)
        for (int c = 0; c < kHc; ++c) {
            const size_t base = ((size_t) t * kHc + c) * kEmbd;
            for (int i = 0; i < kEmbd; ++i) r[(size_t) i] = ref[base + i];
            const double s = stream_rms(r.data()) / stream_rms(&delta[base]);
            for (int i = 0; i < kEmbd; ++i) delta[base + i] *= s;
        }
}

std::vector<double> ref_entry(const Tensors& t, const std::vector<float>& a, const std::vector<float>& m, int n_tok,
                              int p_idx, bool rms) {
    const auto ns = grouped_norm(m, t.at("workspace_entry.norm_s.weight").second, n_tok);
    const auto na = grouped_norm(a, t.at("workspace_entry.norm_a.weight").second, n_tok);
    const auto& A = t.at("workspace_entry.entry_a").second;
    const auto& B = t.at("workspace_entry.entry_b").second;
    const auto gs = fold(t, "workspace_entry.g_state_base", "workspace_entry.g_state_pass", "workspace_entry.g_state_rem", p_idx, true);
    const auto gm = fold(t, "workspace_entry.g_mix_base", "workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem", p_idx, rms);
    std::vector<double> delta((size_t) n_tok * kHcDim), out((size_t) n_tok * kHcDim);
    for (int tk = 0; tk < n_tok; ++tk) {
        double tmp[kRank];
        for (int r = 0; r < kRank; ++r) {
            double s = 0.0;
            for (int k = 0; k < kHcDim; ++k)
                s += ns[(size_t) tk * kHcDim + k] * A[(size_t) r * 2 * kHcDim + k] +
                     na[(size_t) tk * kHcDim + k] * A[(size_t) r * 2 * kHcDim + kHcDim + k];
            tmp[r] = s;
        }
        for (int j = 0; j < kHcDim; ++j) {
            double s = 0.0;
            for (int r = 0; r < kRank; ++r) s += tmp[r] * B[(size_t) j * kRank + r];
            delta[(size_t) tk * kHcDim + j] = s;
        }
    }
    if (rms) rms_match(delta, a, n_tok);
    std::vector<double> ar(kEmbd);
    for (int tk = 0; tk < n_tok; ++tk)
        for (int c = 0; c < kHc; ++c) {
            const size_t base = ((size_t) tk * kHc + c) * kEmbd;
            for (int i = 0; i < kEmbd; ++i) ar[(size_t) i] = a[base + i];
            const double rms_a = stream_rms(ar.data());
            for (int i = 0; i < kEmbd; ++i) {
                const size_t idx = base + i;
                const int j = c * kEmbd + i;
                const double s_hat = ns[idx] * rms_a;
                out[idx] = a[idx] + gs[(size_t) j] * (s_hat - a[idx]) + gm[(size_t) j] * delta[idx];
            }
        }
    return out;
}

std::vector<double> ref_mixer(const Tensors& t, int step, const std::vector<float>& x, const std::vector<float>& m,
                              int n_tok, int p_idx, bool rms) {
    const std::string p = "core_steps." + std::to_string(step) + ".mixer.";
    const auto u = grouped_norm(m, t.at(p + "norm.weight").second, n_tok);
    const auto& A = t.at(p + "mix_a").second;
    const auto& B = t.at(p + "mix_b").second;
    const auto g = fold(t, p + "gamma", p + "gamma_pass", p + "gamma_rem", p_idx, rms);
    const auto dk = fold(t, p + "delta_kappa", p + "dkappa_pass", p + "dkappa_rem", p_idx, rms);
    std::vector<double> delta((size_t) n_tok * kHcDim), out((size_t) n_tok * kHcDim);
    for (int tk = 0; tk < n_tok; ++tk) {
        double tmp[kRank];
        for (int r = 0; r < kRank; ++r) {
            double s = 0.0;
            for (int k = 0; k < kHcDim; ++k) s += u[(size_t) tk * kHcDim + k] * A[(size_t) r * kHcDim + k];
            tmp[r] = s;
        }
        for (int j = 0; j < kHcDim; ++j) {
            double s = 0.0;
            for (int r = 0; r < kRank; ++r) s += tmp[r] * B[(size_t) j * kRank + r];
            delta[(size_t) tk * kHcDim + j] = s;
        }
    }
    if (rms) rms_match(delta, x, n_tok);
    for (size_t idx = 0; idx < out.size(); ++idx) {
        const int j = (int) (idx % kHcDim);
        out[idx] = x[idx] + dk[(size_t) j] * x[idx] + g[(size_t) j] * delta[idx];
    }
    return out;
}

struct Dev {
    float* p = nullptr;
    explicit Dev(const std::vector<float>& h) {
        cudaMalloc(&p, h.size() * sizeof(float));
        cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    explicit Dev(size_t n) { cudaMalloc(&p, n * sizeof(float)); cudaMemset(p, 0, n * sizeof(float)); }
    ~Dev() { cudaFree(p); }
    std::vector<float> get(size_t n) const {
        std::vector<float> h(n);
        cudaMemcpy(h.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost);
        return h;
    }
};

// max |got - want| / rms(want): FP32 against a double reference, scaled by the tensor's magnitude so elements that
// happen to land near zero do not dominate (the rescaled delta can be ~1 where x + delta nearly cancels)
double max_rel_err(const std::vector<float>& got, const std::vector<double>& want) {
    double ss = 0.0;
    for (double w : want) ss += w * w;
    const double scale = std::sqrt(ss / (double) want.size()) + 1e-12;
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = std::fabs((double) got[i] - want[i]) / scale;
        if (!(e <= worst)) worst = e;   // (NaN propagates)
    }
    return worst;
}

bool load(const std::string& dir, const std::string& stem, const Tensors& t, const std::string& mode,
          std::string& summary, std::string& err) {
    write_safetensors(dir + "/" + stem + ".safetensors", t);
    write_sidecar(dir + "/" + stem + ".json", mode);
    return strata::kernels::loop_adapter_load(dir + "/" + stem + ".safetensors", kPasses, 0.0f, kLayers, kEmbd, kHc,
                                              summary, err, false, 0, 1);
}

void check_math(const std::string& dir, bool rms, const std::vector<int>& mixer_steps) {
    using namespace strata::kernels;
    std::mt19937 g(rms ? 1234 : 99);
    const Tensors t = make_adapter(g, mixer_steps);
    std::string summary, err;
    const bool ok = load(dir, rms ? "rms" : "plain", t, rms ? "gated_workspace_rms" : "gated_workspace", summary, err);
    CHECK(ok);
    if (!ok) {
        std::fprintf(stderr, "load: %s\n", err.c_str());
        return;
    }
    std::printf("loaded: %s\n", summary.c_str());
    const std::string mixers = "mixers=" + std::to_string(mixer_steps.size()) + "/" + std::to_string(kCoreLen);
    CHECK(summary.find(mixers) != std::string::npos);
    CHECK((summary.find("delta_rms=1") != std::string::npos) == rms);
    CHECK(loop_adapter().delta_rms == rms);
    CHECK(loop_adapter().mode == "gated_workspace");

    // the schedule runs a mixer exactly on the steps that have one
    const auto sched = build_loop_schedule(kLayers, 4, 0, kLayers, false);
    int extra = 0;
    for (const auto& s : sched) {
        if (s.pass < 1) continue;
        ++extra;
        bool want = false;
        for (int m : mixer_steps) want = want || m == s.core_step;
        CHECK(s.run_cross_pass_mixer == want);
        CHECK(s.run_workspace_entry == (s.core_step == 0));
    }
    CHECK(extra == (kPasses - 1) * kCoreLen);
    const auto visits = build_loop_itinerary(kLayers, 4, std::vector<int64_t>{0, 4});
    for (const auto& v : visits)
        for (const auto& s : v.steps)
            if (s.pass >= 1) CHECK(s.run_cross_pass_mixer == loop_adapter().has_mixer(s.core_step));

    for (int n_tok : {1, 3, 7, 8, 37, 300}) {   // small-batch kernels below 8 tokens, cuBLAS from 8, two chunks at 300
        const size_t n = (size_t) n_tok * kHcDim;
        const auto a = rnd(g, n, 1.5f);
        const auto m = rnd(g, n, 0.8f, 0.1f);
        Dev da(a), dm(m), dout(n);
        for (int p_idx = 0; p_idx < kPasses - 1; ++p_idx) {
            loop_workspace_entry(da.p, dm.p, dout.p, p_idx, n_tok, nullptr);
            cudaDeviceSynchronize();
            const double e = max_rel_err(dout.get(n), ref_entry(t, a, m, n_tok, p_idx, rms));
            if (!(e < 2e-5)) std::fprintf(stderr, "entry rms=%d n_tok=%d p=%d rel_err=%g\n", rms, n_tok, p_idx, e);
            CHECK(e < 2e-5);
            for (int step : mixer_steps) {
                Dev dx(a);   // in place, as verify.cpp / prefill.cpp call it
                loop_cross_pass_mixer(dx.p, dm.p, dx.p, p_idx, step, n_tok, nullptr);
                cudaDeviceSynchronize();
                const double em = max_rel_err(dx.get(n), ref_mixer(t, step, a, m, n_tok, p_idx, rms));
                if (!(em < 2e-5))
                    std::fprintf(stderr, "mixer rms=%d step=%d n_tok=%d p=%d rel_err=%g\n", rms, step, n_tok, p_idx, em);
                CHECK(em < 2e-5);
            }
            for (int step = 0; step < kCoreLen; ++step) {   // a step without a mixer passes R through
                bool has = false;
                for (int s : mixer_steps) has = has || s == step;
                if (has) continue;
                Dev dx(a), dy(n);
                loop_cross_pass_mixer(dx.p, dm.p, dx.p, p_idx, step, n_tok, nullptr);
                loop_cross_pass_mixer(dx.p, dm.p, dy.p, p_idx, step, n_tok, nullptr);
                cudaDeviceSynchronize();
                CHECK(dx.get(n) == a);
                CHECK(dy.get(n) == a);
            }
        }
    }
    CHECK(cudaGetLastError() == cudaSuccess);
    loop_adapter_free();
}

void check_partial_mixer_rejected(const std::string& dir) {
    std::mt19937 g(7);
    Tensors t = make_adapter(g, {1, 3});
    t.erase("core_steps.3.mixer.gamma");
    std::string summary, err;
    CHECK(!load(dir, "partial", t, "gated_workspace_rms", summary, err));
    CHECK(err.find("core_steps.3.mixer.gamma") != std::string::npos);
    strata::kernels::loop_adapter_free();
}

void check_unknown_mode_rejected(const std::string& dir) {
    std::mt19937 g(8);
    std::string summary, err;
    CHECK(!load(dir, "badmode", make_adapter(g, {0, 1, 2, 3}), "residual_refine", summary, err));
    CHECK(err.find("gated_workspace") != std::string::npos);
    strata::kernels::loop_adapter_free();
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("loop_adapter_gpu_test: no CUDA device, skipped\n");
        return 77;
    }
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "strata_loop_adapter_gpu_test";
    std::filesystem::create_directories(dir);
    check_math(dir.string(), true, {1, 3});          // v3: delta_rms_match + sparse mixers
    check_math(dir.string(), true, {0, 1, 2, 3});    // delta_rms_match, dense mixers
    check_math(dir.string(), false, {0, 1, 2, 3});   // the plain gated_workspace math is unchanged
    check_math(dir.string(), false, {2});            // sparse mixers without delta_rms_match
    check_partial_mixer_rejected(dir.string());
    check_unknown_mode_rejected(dir.string());
    std::filesystem::remove_all(dir);
    std::printf("loop_adapter_gpu_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
