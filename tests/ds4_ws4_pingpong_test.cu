// tests/ds4_ws4_pingpong_test.cu - WS4 unit tests:
//   Part A: x3::win_experts split (do_experts=true/false interleaved across 2 disjoint buffer sets G0/G1)
//           vs monolithic x3::win_experts -> bit-exact memcmp == 0 for both T=1 and T=4.
//   Part B: pcie::overlap_stream_count (WS4a contention- and parallel-NVMe-aware cold overlap gate).
//   Part C: kRing - 8 JIT throttle & per-group monotonic lookahead tag isolation across g.nl = 80 (> kRing).
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "ds4_pcie.hpp"
#include "maya/kernels/exl3.hpp"
#include "maya/kernels/glm_fast.hpp"

namespace ex = maya::kernels::exl3;
namespace gf = maya::kernels::glmf;
namespace pcie = maya::ds4::pcie;

#define CHECK(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    std::exit(1); } } while (0)

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    std::exit(1); } } while (0)

struct HostMat {
    std::vector<uint32_t> tr;
    std::vector<uint16_t> suh, svh;
};

static uint16_t f32_to_f16_simple(float x) {
    // Simple round-to-nearest-even FP16 encoder for small normal test values
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int exp = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return (uint16_t) s;
    if (exp >= 31) return (uint16_t) (s | 0x7c00u);
    return (uint16_t) (s | ((uint32_t) exp << 10) | (mant >> 13));
}

static HostMat make_mat(int K, int N, int k2, int cb, std::mt19937& rng) {
    HostMat h;
    const size_t ntiles = ((size_t) K / 16) * ((size_t) N / 16);
    const size_t words = ntiles * (size_t) k2 * 4;
    h.tr.resize(words);
    std::uniform_int_distribution<uint32_t> ud(0, 0xffffffffu);
    for (auto& w : h.tr) w = ud(rng);
    std::uniform_real_distribution<float> fd(-0.5f, 0.5f);
    h.suh.resize((size_t) K);
    h.svh.resize((size_t) N);
    for (int i = 0; i < K; ++i) {
        float v = fd(rng);
        if (std::fabs(v) < 0.05f) v = 0.1f;
        h.suh[(size_t) i] = f32_to_f16_simple(v);
    }
    for (int i = 0; i < N; ++i) {
        float v = fd(rng);
        if (std::fabs(v) < 0.05f) v = -0.1f;
        h.svh[(size_t) i] = f32_to_f16_simple(v);
    }
    (void) cb;
    return h;
}

template <class T>
static T* dev_copy(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

struct GroupDev {
    int T = 0, K = 0, E = 0, F = 0;
    float *x = nullptr, *h = nullptr, *part = nullptr, *sh = nullptr, *out_mono = nullptr, *out_split = nullptr;
    float *plan_w = nullptr, *cpu_part = nullptr;
    int *cpu_flag = nullptr, *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
    unsigned long long *plan_ptr = nullptr, *grp_ptr = nullptr;
    unsigned* wait_flag = nullptr;   // host-mapped
};

static GroupDev make_group(int T, int K, int E, int F, const std::vector<uint8_t*>& d_blobs, std::mt19937& rng) {
    GroupDev g;
    g.T = T; g.K = K; g.E = E; g.F = F;
    const int P = T * 8;
    std::uniform_real_distribution<float> fd(-1.0f, 1.0f);
    std::vector<float> hx((size_t) T * E), hsh((size_t) T * E), hcpu((size_t) T * E), hw((size_t) P);
    for (auto& v : hx) v = fd(rng);
    for (auto& v : hsh) v = fd(rng);
    for (auto& v : hcpu) v = fd(rng);
    for (auto& v : hw) v = std::fabs(fd(rng)) * 0.25f + 0.05f;
    std::vector<int> hflag((size_t) T, 1);
    std::vector<unsigned long long> hplan((size_t) P, 0ull);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < K; ++i) {
            // Mix VRAM blobs (some shared across tokens) and CPU-only (0) picks
            int idx = (t * 3 + i) % 5;
            hplan[(size_t) t * 8 + i] = (idx < 4) ? (unsigned long long) d_blobs[(size_t) idx] : 0ull;
        }
    }
    g.x = dev_copy(hx);
    g.sh = dev_copy(hsh);
    g.cpu_part = dev_copy(hcpu);
    g.plan_w = dev_copy(hw);
    g.cpu_flag = dev_copy(hflag);
    g.plan_ptr = dev_copy(hplan);
    CK(cudaMalloc(&g.h, (size_t) P * F * sizeof(float)));
    CK(cudaMalloc(&g.part, (size_t) P * E * sizeof(float)));
    CK(cudaMalloc(&g.out_mono, (size_t) T * E * sizeof(float)));
    CK(cudaMalloc(&g.out_split, (size_t) T * E * sizeof(float)));
    CK(cudaMalloc(&g.grp_ptr, (size_t) P * sizeof(unsigned long long)));
    CK(cudaMalloc(&g.grp_start, (size_t) (P + 1) * sizeof(int)));
    CK(cudaMalloc(&g.grp_ent, (size_t) P * sizeof(int)));
    CK(cudaMalloc(&g.n_groups, 4 * sizeof(int)));
    CK(cudaHostAlloc(&g.wait_flag, 64, cudaHostAllocMapped));
    *g.wait_flag = 0u;
    return g;
}

static void free_group(GroupDev& g) {
    cudaFree(g.x); cudaFree(g.h); cudaFree(g.part); cudaFree(g.sh);
    cudaFree(g.out_mono); cudaFree(g.out_split); cudaFree(g.plan_w);
    cudaFree(g.cpu_part); cudaFree(g.cpu_flag); cudaFree(g.plan_ptr);
    cudaFree(g.grp_ptr); cudaFree(g.grp_start); cudaFree(g.grp_ent); cudaFree(g.n_groups);
    cudaFreeHost(g.wait_flag);
}

static ex::WinArgs build_wa(const GroupDev& g, const ex::ExpertLayout& lay, float* out, unsigned wait_val) {
    ex::WinArgs wa;
    wa.grp_ptr = g.grp_ptr;
    wa.grp_start = g.grp_start;
    wa.grp_ent = g.grp_ent;
    wa.n_groups = g.n_groups;
    wa.plan_ptr = g.plan_ptr;
    wa.plan_w = g.plan_w;
    wa.cpu_part = g.cpu_part;
    wa.cpu_stride = (size_t) g.E;
    wa.cpu_flag = g.cpu_flag;
    wa.wait_ptr = wait_val > 0 ? g.wait_flag : nullptr;
    wa.wait_val = wait_val;
    wa.x = g.x;
    wa.x_stride = (size_t) g.E;
    wa.h = g.h;
    wa.part = g.part;
    wa.sh_out = g.sh;
    wa.out = out;
    wa.out_stride = (size_t) g.E;
    wa.lay = lay;
    wa.T = g.T;
    wa.k = g.K;
    wa.n_embd = g.E;
    wa.n_ff = g.F;
    wa.limit = 7.0f;
    return wa;
}

static void run_part_a(int T0, int T1) {
    const int E = 256, F = 256, K = 6, k2 = 6, cb = 0;
    std::mt19937 rng(20261223u + (unsigned) (T0 * 31 + T1));
    ex::ExpertLayout lay;
    lay.cb = cb;
    std::vector<uint8_t*> d_blobs(4, nullptr);
    for (int e = 0; e < 4; ++e) {
        HostMat p0 = make_mat(E, F, k2, cb, rng);
        HostMat p1 = make_mat(E, F, k2, cb, rng);
        HostMat p2 = make_mat(F, E, k2, cb, rng);
        HostMat* ps[3] = {&p0, &p1, &p2};
        std::vector<uint8_t> blob;
        size_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t o_suh = at;
            const size_t o_svh = o_suh + ps[r]->suh.size() * 2;
            const size_t o_tr = o_svh + ps[r]->svh.size() * 2 + 4;
            at = o_tr + ps[r]->tr.size() * 4;
            blob.resize(at);
            std::memcpy(&blob[o_suh], ps[r]->suh.data(), ps[r]->suh.size() * 2);
            std::memcpy(&blob[o_svh], ps[r]->svh.data(), ps[r]->svh.size() * 2);
            std::memcpy(&blob[o_tr], ps[r]->tr.data(), ps[r]->tr.size() * 4);
            lay.suh[r] = o_suh;
            lay.svh[r] = o_svh;
            lay.trellis[r] = o_tr;
            lay.k2[r] = k2;
        }
        d_blobs[(size_t) e] = dev_copy(blob);
    }

    GroupDev g0 = make_group(T0, K, E, F, d_blobs, rng);
    GroupDev g1 = make_group(T1, K, E, F, d_blobs, rng);
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    // 1. Monolithic reference for G0 and G1
    for (GroupDev* g : {&g0, &g1}) {
        gf::MoeWin mw{};
        mw.plan_ptr = g->plan_ptr; mw.T = g->T; mw.k = g->K;
        mw.grp_ptr = g->grp_ptr; mw.grp_start = g->grp_start; mw.grp_ent = g->grp_ent; mw.n_groups = g->n_groups;
        gf::moe_win_group(mw, st);
        ex::WinArgs wa = build_wa(*g, lay, g->out_mono, 0u);
        CHECK(ex::win_experts(wa, st));
    }
    CK(cudaStreamSynchronize(st));

    // 2. Interleaved ping-pong split: G0(do_experts) -> G1(do_experts) -> G0(wait+do_combine) -> G1(wait+do_combine)
    *g0.wait_flag = 0u;
    *g1.wait_flag = 0u;
    {
        gf::MoeWin mw0{};
        mw0.plan_ptr = g0.plan_ptr; mw0.T = g0.T; mw0.k = g0.K;
        mw0.grp_ptr = g0.grp_ptr; mw0.grp_start = g0.grp_start; mw0.grp_ent = g0.grp_ent; mw0.n_groups = g0.n_groups;
        gf::moe_win_group(mw0, st);
        // Pass non-null UNSATISFIED wait_ptr/wait_val (999u while *wait_flag == 0u) into Phase 1:
        // proves do_experts=true, do_combine=false never spins on wait_ptr (matching layer(..., pp_phase=1)).
        ex::WinArgs w0p1 = build_wa(g0, lay, g0.out_split, 999u);
        w0p1.do_experts = true; w0p1.do_combine = false;
        CHECK(ex::win_experts(w0p1, st));

        gf::MoeWin mw1{};
        mw1.plan_ptr = g1.plan_ptr; mw1.T = g1.T; mw1.k = g1.K;
        mw1.grp_ptr = g1.grp_ptr; mw1.grp_start = g1.grp_start; mw1.grp_ent = g1.grp_ent; mw1.n_groups = g1.n_groups;
        gf::moe_win_group(mw1, st);
        ex::WinArgs w1p1 = build_wa(g1, lay, g1.out_split, 999u);
        w1p1.do_experts = true; w1p1.do_combine = false;
        CHECK(ex::win_experts(w1p1, st));

        ex::WinArgs w0p2 = build_wa(g0, lay, g0.out_split, 11u);
        w0p2.do_experts = false; w0p2.do_combine = true;
        CHECK(ex::win_experts(w0p2, st));

        ex::WinArgs w1p2 = build_wa(g1, lay, g1.out_split, 22u);
        w1p2.do_experts = false; w1p2.do_combine = true;
        CHECK(ex::win_experts(w1p2, st));
    }
    // Simulate serve_lane asynchronously satisfying G0 then G1 flags while stream runs
    std::thread srv([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile unsigned*) g0.wait_flag = 11u;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile unsigned*) g1.wait_flag = 22u;
    });
    CK(cudaStreamSynchronize(st));
    srv.join();

    // Assert bit-exact memcmp == 0 for both G0 and G1
    for (int gi = 0; gi < 2; ++gi) {
        const GroupDev& g = gi == 0 ? g0 : g1;
        std::vector<float> a((size_t) g.T * E), b((size_t) g.T * E);
        CK(cudaMemcpy(a.data(), g.out_mono, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), g.out_split, b.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(a.data(), b.data(), a.size() * 4) == 0);
    }
    CK(cudaStreamDestroy(st));
    free_group(g0);
    free_group(g1);
    for (uint8_t* p : d_blobs) cudaFree(p);
    std::printf("  Part A (x3::win_experts interleaved split vs monolithic T0=%d T1=%d): BIT-EXACT OK\n", T0, T1);
}

static void run_part_b() {
    pcie::Costs k;
    k.c = 0.50; k.oc = 0.04; k.p = 0.25; k.op = 0.05; k.g = 0.03; k.disk = 1.10;
    // 1. Single-stream narrow warm (n_u=5, n_cold=2, n_warm=3): t_warm_0 = 0.04 + 0.34*3 = 1.06 < 1.10 -> 0!
    CHECK(pcie::overlap_stream_count(5, 2, 4, k, 0.34, 1.47, 2, 4) == 0);
    // 2. Parallel wide warm (n_u=10, n_cold=2, n_warm=8, 2x NVMe 4 readers -> par_rd=2, t_disk_par=1.10):
    //    s=4..5 hides 1.10 ms AND strictly beats solo 3.44 ms!
    int s_par2 = pcie::overlap_stream_count(10, 2, 5, k, 0.34, 1.47, 2, 4);
    CHECK(s_par2 >= 3 && s_par2 <= 5);
    // 3. Single NVMe drive (n_parts=1, n_cold=2 -> t_disk_par=2.20): must keep enough warm work >= 2.20 ms
    int s_1drv = pcie::overlap_stream_count(10, 2, 5, k, 0.34, 1.47, 1, 4);
    CHECK(s_1drv < s_par2);
    // 4. Severe contention (alpha=2.2): offloading hurts warm CPU -> refuses to stream
    CHECK(pcie::overlap_stream_count(8, 2, 2, k, 0.34, 2.20, 2, 4) == 0);
    // 5. Degenerate inputs -> 0
    CHECK(pcie::overlap_stream_count(2, 2, 4, k, 0.34, 1.2, 2, 4) == 0);
    CHECK(pcie::overlap_stream_count(6, 0, 4, k, 0.34, 1.2, 2, 4) == 0);
    std::printf("  Part B (WS4a overlap_stream_count): OK (s_par2=%d, s_1drv=%d)\n", s_par2, s_1drv);
}

static void run_part_c() {
    // Verify kRing - 8 JIT throttle over g.nl = 80 (160 slots > kRing = 64) with zero overwrite + per-group tag isolation
    constexpr int kRing = 64;
    constexpr int nl = 80;
    std::atomic<unsigned> lane_done{0};
    std::atomic<int> ring_layer[kRing];
    unsigned ring_tag[kRing] = {};
    int8_t ring_grp[kRing] = {};
    std::atomic<unsigned> ring_req[kRing];
    for (int i = 0; i < kRing; ++i) { ring_layer[i].store(-1); ring_req[i].store(0); }

    std::atomic<bool> bad{false};
    std::atomic<int> consumed{0};
    // Per-group lookahead tag check across host_free skips (every 7th layer skipped!)
    std::vector<unsigned> ahead_for_pp[2];
    ahead_for_pp[0].assign(nl + 4, 0u);
    ahead_for_pp[1].assign(nl + 4, 0u);

    std::thread consumer([&] {
        unsigned next = 1;
        while (consumed.load() < 2 * (nl - (nl + 6) / 7)) {
            const int sl = (int) (next % kRing);
            if (ring_req[sl].load(std::memory_order_acquire) != next) continue;
            const int li = ring_layer[sl].load(std::memory_order_acquire);
            const int g = (int) ring_grp[sl];
            const unsigned tag = ring_tag[sl];
            if (g != 0 && g != 1) bad.store(true);
            // Verify tag matches previous non-skipped prediction written for this group
            if (li >= 2 && (li - 1) % 7 != 0 && ahead_for_pp[g][(size_t) li] != tag) bad.store(true);
            // Write L+1 and L+2 predictions for this group ONLY (never clobbering 1-g!)
            ahead_for_pp[g][(size_t) (li + 1)] = tag + 1u;
            ahead_for_pp[g][(size_t) (li + 2)] = tag + 2u;
            lane_done.store(next, std::memory_order_release);
            ++next;
            consumed.fetch_add(1);
        }
    });

    unsigned seq_issued = 0;
    const unsigned base[2] = {1000u, 2000u};
    for (int il = 0; il < nl; ++il) {
        if (il % 7 == 0) continue;   // simulate host_free layer skip
        for (int g = 0; g < 2; ++g) {
            while ((unsigned) (seq_issued - lane_done.load(std::memory_order_acquire)) >= (unsigned) (kRing - 8))
                std::this_thread::yield();
            const unsigned sq = ++seq_issued;
            const int sl = (int) (sq % kRing);
            // Must never overwrite an unconsumed slot!
            CHECK(sq <= kRing || lane_done.load(std::memory_order_acquire) >= sq - kRing + 8);
            ring_grp[sl] = (int8_t) g;
            ring_tag[sl] = base[g] + (unsigned) il;
            ring_layer[sl].store(il, std::memory_order_release);
            ring_req[sl].store(sq, std::memory_order_release);
        }
    }
    consumer.join();
    CHECK(!bad.load());
    CHECK(seq_issued > (unsigned) kRing);
    std::printf("  Part C (kRing=%d JIT throttle over nl=%d, seq_issued=%u + per-group tag isolation): OK\n",
                kRing, nl, seq_issued);
}

int main() {
    std::printf("ds4_ws4_pingpong_test:\n");
    run_part_a(1, 1);
    run_part_a(4, 4);
    run_part_a(1, 4);
    run_part_b();
    run_part_c();
    std::printf("ALL OK\n");
    return 0;
}
