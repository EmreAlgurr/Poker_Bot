#pragma once

#include "eval.hpp"
#include "mccfr_engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <omp.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace poker_cpp {

// v4 Pluribus-Class packed uint64_t infoset key layout (zero allocations!):
// bits  0..1  : street (0..3)
// bit   2     : role (0=SB/IP-pre/OOP-post, 1=BB/OOP-pre/IP-post)
// bits  3..10 : bucket (8 bits: 0..168 exact preflop, 0..63 2D postflop)
// bits 11..12 : tex (0..3)
// bits 13..14 : prior_agg (0..2)
// bits 15..16 : spr_bucket (0=short <3, 1=med 3..8, 2=deep >8)
// bits 17..21 : legal_mask (5 bits: f=1, c=2, m=4, l=8, a=16)
// bits 22..24 : hist_len (0..4)
// bits 25..36 : 4 history chars packed 3 bits each (0..4)
inline uint64_t pack_v4_key(
    int street,
    int role,
    int bucket,
    int tex,
    int prior_agg,
    int spr_bucket,
    uint32_t legal_mask,
    uint32_t hist_packed,
    int hist_len
) {
    return (static_cast<uint64_t>(street & 3))
         | (static_cast<uint64_t>(role & 1) << 2)
         | (static_cast<uint64_t>(bucket & 255) << 3)
         | (static_cast<uint64_t>(tex & 3) << 11)
         | (static_cast<uint64_t>(prior_agg & 3) << 13)
         | (static_cast<uint64_t>(spr_bucket & 3) << 15)
         | (static_cast<uint64_t>(legal_mask & 31) << 17)
         | (static_cast<uint64_t>(hist_len & 7) << 22)
         | (static_cast<uint64_t>(hist_packed & 0xFFFu) << 25);
}

inline int compute_spr_bucket(int eff_stack, int pot) {
    if (pot <= 0) return 2;
    double spr = static_cast<double>(eff_stack) / static_cast<double>(pot);
    if (spr < 3.0) return 0;
    if (spr <= 8.0) return 1;
    return 2;
}

// Compact float CFRNode for v4 (44 bytes vs 88 bytes -> fits 500k+ infosets in ~30 MB RAM!)
struct CFRNodeV4 {
    uint8_t n_acts = 0;
    uint8_t acts[5] = {0};
    float regret_sum[5] = {0.0f};
    float strategy_sum[5] = {0.0f};

    inline void get_strategy(double* out) const {
        double pos = 0.0;
        for (int i = 0; i < n_acts; ++i) {
            if (regret_sum[i] > 0.0f) pos += static_cast<double>(regret_sum[i]);
        }
        if (pos > 0.0) {
            double inv = 1.0 / pos;
            for (int i = 0; i < n_acts; ++i) {
                out[i] = (regret_sum[i] > 0.0f) ? (static_cast<double>(regret_sum[i]) * inv) : 0.0;
            }
        } else {
            double u = 1.0 / std::max<int>(1, n_acts);
            for (int i = 0; i < n_acts; ++i) out[i] = u;
        }
    }

    inline void get_average_strategy(double* out) const {
        double s = 0.0;
        for (int i = 0; i < n_acts; ++i) s += static_cast<double>(strategy_sum[i]);
        if (s > 1e-12) {
            double inv = 1.0 / s;
            for (int i = 0; i < n_acts; ++i) out[i] = static_cast<double>(strategy_sum[i]) * inv;
        } else {
            double u = 1.0 / std::max<int>(1, n_acts);
            for (int i = 0; i < n_acts; ++i) out[i] = u;
        }
    }
};

struct V4TrainStats {
    int64_t total_iterations = 0;
    int64_t iterations_added = 0;
    int infosets = 0;
    double avg_regret = 0.0;
    double strategy_delta = 0.0;
    double elapsed_seconds = 0.0;
    int threads_used = 1;
};

struct V4QueryResult {
    int found = 0;          // 1=exact match, 2=fallback match, 0=miss
    double prob_f = 0.0;
    double prob_c = 0.0;
    double prob_m = 0.0;
    double prob_l = 0.0;
    double prob_a = 0.0;
    double prob_raise_total = 0.0;
    int best_action = 1;    // 0=f, 1=c, 2=m, 3=l, 4=a
};

class CppMCCFRV4Trainer {
public:
    static constexpr int STACK_SIZE = 200; // 100 BB (SB=1, BB=2)
    static constexpr uint32_t CKPT_MAGIC = 0x504B4334u; // "PKC4"

    std::unordered_map<uint64_t, CFRNodeV4> nodes;
    int64_t total_iterations = 0;
    double avg_regret = 0.0;
    double strategy_delta = 0.0;

    bool load_checkpoint(const char* path) {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;

        uint32_t magic = 0;
        f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != CKPT_MAGIC) return false;

        f.read(reinterpret_cast<char*>(&total_iterations), sizeof(total_iterations));
        f.read(reinterpret_cast<char*>(&avg_regret), sizeof(avg_regret));
        f.read(reinterpret_cast<char*>(&strategy_delta), sizeof(strategy_delta));

        uint32_t n_nodes = 0;
        f.read(reinterpret_cast<char*>(&n_nodes), sizeof(n_nodes));
        nodes.clear();
        nodes.reserve(static_cast<size_t>(n_nodes * 1.25) + 1024);
        for (uint32_t i = 0; i < n_nodes; ++i) {
            uint64_t key = 0;
            CFRNodeV4 nd{};
            f.read(reinterpret_cast<char*>(&key), sizeof(key));
            f.read(reinterpret_cast<char*>(&nd), sizeof(CFRNodeV4));
            nodes.emplace(key, nd);
        }
        return f.good();
    }

    bool save_checkpoint(const char* path) const {
        std::string tmp = std::string(path) + ".tmp";
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f.is_open()) return false;

        uint32_t magic = CKPT_MAGIC;
        f.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        f.write(reinterpret_cast<const char*>(&total_iterations), sizeof(total_iterations));
        f.write(reinterpret_cast<const char*>(&avg_regret), sizeof(avg_regret));
        f.write(reinterpret_cast<const char*>(&strategy_delta), sizeof(strategy_delta));

        uint32_t n_nodes = static_cast<uint32_t>(nodes.size());
        f.write(reinterpret_cast<const char*>(&n_nodes), sizeof(n_nodes));
        for (const auto& kv : nodes) {
            f.write(reinterpret_cast<const char*>(&kv.first), sizeof(uint64_t));
            f.write(reinterpret_cast<const char*>(&kv.second), sizeof(CFRNodeV4));
        }
        f.close();
        if (!f.good()) return false;
        std::remove(path);
        return std::rename(tmp.c_str(), path) == 0;
    }

    V4TrainStats train_parallel(int64_t iterations, int num_threads, uint64_t seed) {
        auto t0 = std::chrono::steady_clock::now();
        if (num_threads <= 0) {
            num_threads = std::max(1, omp_get_max_threads() - 2);
        }
        num_threads = std::min(num_threads, 32);

        // Snapshot sample of existing strategies for strategy_delta
        std::unordered_map<uint64_t, std::array<double, 5>> prev_sample;
        if (!nodes.empty()) {
            size_t step = std::max<size_t>(1, nodes.size() / 4000);
            size_t idx = 0;
            prev_sample.reserve(4096);
            for (const auto& kv : nodes) {
                if ((idx++ % step) == 0) {
                    std::array<double, 5> p{};
                    kv.second.get_average_strategy(p.data());
                    prev_sample.emplace(kv.first, p);
                }
            }
        }

        // Train in chunks with periodic global merge + DCFR discounting (Pluribus-style!)
        int64_t chunk_size = std::min<int64_t>(iterations, 4000000LL);
        if (chunk_size < 200000LL) chunk_size = iterations;

        int64_t done = 0;
        int chunk_idx = 0;
        while (done < iterations) {
            int64_t this_chunk = std::min<int64_t>(chunk_size, iterations - done);
            int64_t base_iter = total_iterations;
            int64_t per_thread = (this_chunk + num_threads - 1) / num_threads;

            std::vector<std::unordered_map<uint64_t, CFRNodeV4>> locals(num_threads);

            #pragma omp parallel num_threads(num_threads)
            {
                int tid = omp_get_thread_num();
                auto& lmap = locals[tid];
                lmap.reserve(nodes.size() + 32768);
                // Seed worker with current global regrets (so workers refine existing Nash!)
                for (const auto& kv : nodes) {
                    CFRNodeV4 copy = kv.second;
                    // Zero local strategy_sum so we only accumulate delta in this chunk
                    for (int a = 0; a < 5; ++a) copy.strategy_sum[a] = 0.0f;
                    lmap.emplace(kv.first, copy);
                }

                int64_t my_start = tid * per_thread;
                int64_t my_end = std::min<int64_t>(this_chunk, my_start + per_thread);
                int64_t my_iters = std::max<int64_t>(0, my_end - my_start);
                FastRng rng(seed ^ (0xD1B54A32D192ED03ULL * static_cast<uint64_t>(tid + 1 + chunk_idx * 37)));
                run_worker_iters(lmap, my_iters, base_iter + my_start, rng);
            }

            // Merge thread-local tables cleanly without doubling regrets!
            for (auto& kv : nodes) {
                for (int a = 0; a < kv.second.n_acts; ++a) {
                    kv.second.regret_sum[a] = 0.0f;
                }
            }

            float inv_t = 1.0f / static_cast<float>(num_threads);
            for (int tid = 0; tid < num_threads; ++tid) {
                for (const auto& kv : locals[tid]) {
                    auto it = nodes.find(kv.first);
                    if (it == nodes.end()) {
                        CFRNodeV4 ins = kv.second;
                        for (int a = 0; a < ins.n_acts; ++a) {
                            ins.regret_sum[a] = std::max(0.0f, ins.regret_sum[a] * inv_t);
                        }
                        nodes.emplace(kv.first, ins);
                    } else {
                        CFRNodeV4& dst = it->second;
                        const CFRNodeV4& src = kv.second;
                        for (int a = 0; a < dst.n_acts; ++a) {
                            dst.regret_sum[a] += std::max(0.0f, src.regret_sum[a]) * inv_t;
                            dst.strategy_sum[a] += src.strategy_sum[a];
                        }
                    }
                }
                locals[tid].clear();
            }

            if (total_iterations > 0) {
                for (auto& kv : nodes) {
                    for (int a = 0; a < kv.second.n_acts; ++a) {
                        kv.second.regret_sum[a] *= 0.97f;
                    }
                }
            }

            total_iterations += this_chunk;
            done += this_chunk;
            ++chunk_idx;
        }

        compute_convergence(prev_sample);

        auto t1 = std::chrono::steady_clock::now();
        V4TrainStats st{};
        st.total_iterations = total_iterations;
        st.iterations_added = iterations;
        st.infosets = static_cast<int>(nodes.size());
        st.avg_regret = avg_regret;
        st.strategy_delta = strategy_delta;
        st.elapsed_seconds = std::chrono::duration<double>(t1 - t0).count();
        st.threads_used = num_threads;
        return st;
    }

    V4QueryResult query(
        int street,
        int role,
        int bucket,
        int tex,
        int prior_agg,
        int spr_bucket,
        uint32_t legal_mask,
        uint32_t hist_packed,
        int hist_len
    ) const {
        V4QueryResult qr{};
        if (nodes.empty()) return qr;

        // 1. Exact lookup
        uint64_t k = pack_v4_key(street, role, bucket, tex, prior_agg, spr_bucket, legal_mask, hist_packed, hist_len);
        auto it = nodes.find(k);
        if (it != nodes.end()) {
            fill_query_result(qr, it->second, 1);
            return qr;
        }

        // 2. Fallback: try neighboring SPR buckets
        for (int s = 0; s < 3; ++s) {
            if (s == spr_bucket) continue;
            uint64_t k2 = pack_v4_key(street, role, bucket, tex, prior_agg, s, legal_mask, hist_packed, hist_len);
            auto it2 = nodes.find(k2);
            if (it2 != nodes.end()) {
                fill_query_result(qr, it2->second, 2);
                return qr;
            }
        }

        // 3. Fallback: try shorter history (last action or empty)
        if (hist_len > 0) {
            uint64_t k3 = pack_v4_key(street, role, bucket, tex, prior_agg, spr_bucket, legal_mask, 0u, 0);
            auto it3 = nodes.find(k3);
            if (it3 != nodes.end()) {
                fill_query_result(qr, it3->second, 2);
                return qr;
            }
        }

        // 4. Fallback: try adjacent bucket (same strength tier, draw_tier=0 on postflop)
        if (street > 0 && (bucket & 3) != 0) {
            uint64_t k4 = pack_v4_key(street, role, bucket & ~3, tex, prior_agg, spr_bucket, legal_mask, hist_packed, hist_len);
            auto it4 = nodes.find(k4);
            if (it4 != nodes.end()) {
                fill_query_result(qr, it4->second, 2);
                return qr;
            }
        }

        return qr;
    }

private:
    static void fill_query_result(V4QueryResult& qr, const CFRNodeV4& nd, int found_flag) {
        double probs[5] = {0.0};
        nd.get_average_strategy(probs);
        qr.found = found_flag;
        double best_p = -1.0;
        for (int i = 0; i < nd.n_acts; ++i) {
            int ac = nd.acts[i];
            double p = probs[i];
            if (ac == 0) qr.prob_f = p;
            else if (ac == 1) qr.prob_c = p;
            else if (ac == 2) qr.prob_m = p;
            else if (ac == 3) qr.prob_l = p;
            else if (ac == 4) qr.prob_a = p;
            if (p > best_p) {
                best_p = p;
                qr.best_action = ac;
            }
        }
        qr.prob_raise_total = qr.prob_m + qr.prob_l + qr.prob_a;
    }

    static inline int bet_target_v4(
        int act,
        int street,
        int pot,
        int to_call,
        int my_bet,
        int my_stack,
        int opp_stack
    ) {
        int max_eff = std::min(my_stack, opp_stack + to_call);
        if (max_eff <= 0) return 0;
        if (act == 4) {
            // Overbet (150% pot) or All-in if stack is short
            if (street == 0) return max_eff; // Preflop jam
            int ob = to_call + static_cast<int>((pot + to_call) * 1.50);
            return std::min(max_eff, std::max(to_call + 4, ob));
        }
        int target = 0;
        if (street == 0) {
            if (to_call == 1 && my_bet == 1) {
                target = (act == 2) ? 4 : 6; // 2.5x open vs 3.5x open
            } else {
                double mult = (act == 2) ? 2.5 : 3.5;
                target = to_call + std::max(2, static_cast<int>(to_call * mult));
            }
        } else {
            // Postflop: m = 33% pot, l = 75% pot (true Pluribus/GTO sizing geometry!)
            double frac = (act == 2) ? 0.33 : 0.75;
            target = to_call + std::max(2, static_cast<int>((pot + to_call) * frac));
        }
        return std::min(max_eff, std::max(to_call + 2, target));
    }

    static double cfr_traverse_v4(
        std::unordered_map<uint64_t, CFRNodeV4>& lmap,
        FastRng& rng,
        int traverser,
        double iter_weight,
        const int buckets[2][4],
        const int textures[4],
        int winner_p0,
        int street,
        int actor,
        int stack0,
        int stack1,
        int bet0,
        int bet1,
        int pot,
        int prior_agg,
        uint32_t hist_pack,
        int hist_len,
        int raises_on_street,
        int acted_count
    ) {
        int other = 1 - actor;
        int my_stack = (actor == 0) ? stack0 : stack1;
        int opp_stack = (actor == 0) ? stack1 : stack0;
        int my_bet = (actor == 0) ? bet0 : bet1;
        int opp_bet = (actor == 0) ? bet1 : bet0;
        int to_call = std::max(0, opp_bet - my_bet);

        uint8_t legal[5];
        int n_acts = 0;
        uint32_t lmask = 0;
        if (to_call > 0) {
            legal[n_acts++] = 0; lmask |= 1u;
            legal[n_acts++] = 1; lmask |= 2u;
        } else {
            legal[n_acts++] = 1; lmask |= 2u;
        }

        int max_raises = (street == 0) ? 3 : 2;
        if (my_stack > to_call && opp_stack > 0 && raises_on_street < max_raises) {
            int eff_after = std::min(my_stack - to_call, opp_stack);
            if (eff_after > 0) {
                if (eff_after <= static_cast<int>(pot * 0.45) + 4) {
                    legal[n_acts++] = 4; lmask |= 16u;
                } else {
                    legal[n_acts++] = 2; lmask |= 4u;
                    legal[n_acts++] = 3; lmask |= 8u;
                    if (eff_after >= static_cast<int>(pot * 1.1) || street == 3) {
                        legal[n_acts++] = 4; lmask |= 16u;
                    }
                }
            }
        }

        int spr_b = compute_spr_bucket(std::min(my_stack, opp_stack), pot);
        int role = (street == 0) ? actor : (1 - actor);
        uint64_t key = pack_v4_key(
            street, role, buckets[actor][street], textures[street],
            prior_agg, spr_b, lmask, hist_pack, hist_len
        );

        auto& node = lmap[key];
        if (node.n_acts == 0) {
            node.n_acts = static_cast<uint8_t>(n_acts);
            for (int i = 0; i < n_acts; ++i) node.acts[i] = legal[i];
        }

        double strat[5];
        node.get_strategy(strat);

        auto apply_branch = [&](int act) -> double {
            if (act == 0) { // fold
                int p0_cont = STACK_SIZE - stack0;
                int p1_cont = STACK_SIZE - stack1;
                if (actor == 0) {
                    return (traverser == 0) ? static_cast<double>(-p0_cont) : static_cast<double>(p0_cont);
                } else {
                    return (traverser == 0) ? static_cast<double>(p1_cont) : static_cast<double>(-p1_cont);
                }
            }
            if (act == 1) { // check or call
                int add = std::min(to_call, my_stack);
                int ns0 = stack0 - (actor == 0 ? add : 0);
                int ns1 = stack1 - (actor == 1 ? add : 0);
                int nb0 = bet0 + (actor == 0 ? add : 0);
                int nb1 = bet1 + (actor == 1 ? add : 0);
                int npot = pot + add;
                bool closes = (to_call > 0) || (acted_count >= 1);
                if (closes) {
                    if (street == 3 || ns0 == 0 || ns1 == 0) {
                        if (winner_p0 == 0) return 0.0;
                        int p0_cont = STACK_SIZE - ns0;
                        int p1_cont = STACK_SIZE - ns1;
                        if (winner_p0 > 0) {
                            return (traverser == 0) ? static_cast<double>(p1_cont) : static_cast<double>(-p1_cont);
                        } else {
                            return (traverser == 0) ? static_cast<double>(-p0_cont) : static_cast<double>(p0_cont);
                        }
                    }
                    int next_agg = std::min(2, prior_agg + (raises_on_street > 0 ? 1 : 0));
                    return cfr_traverse_v4(
                        lmap, rng, traverser, iter_weight, buckets, textures, winner_p0,
                        street + 1, 1, ns0, ns1, 0, 0, npot, next_agg, 0u, 0, 0, 0
                    );
                }
                int nhlen = hist_len;
                uint32_t nhpack = push_hist(hist_pack, nhlen, 1);
                return cfr_traverse_v4(
                    lmap, rng, traverser, iter_weight, buckets, textures, winner_p0,
                    street, other, ns0, ns1, nb0, nb1, npot, prior_agg, nhpack, nhlen, raises_on_street, acted_count + 1
                );
            }
            int add = bet_target_v4(act, street, pot, to_call, my_bet, my_stack, opp_stack);
            int ns0 = stack0 - (actor == 0 ? add : 0);
            int ns1 = stack1 - (actor == 1 ? add : 0);
            int nb0 = bet0 + (actor == 0 ? add : 0);
            int nb1 = bet1 + (actor == 1 ? add : 0);
            int nhlen = hist_len;
            uint32_t nhpack = push_hist(hist_pack, nhlen, act);
            return cfr_traverse_v4(
                lmap, rng, traverser, iter_weight, buckets, textures, winner_p0,
                street, other, ns0, ns1, nb0, nb1, pot + add, prior_agg, nhpack, nhlen, raises_on_street + 1, acted_count + 1
            );
        };

        if (actor == traverser) {
            double utils[5];
            double node_u = 0.0;
            for (int i = 0; i < n_acts; ++i) {
                utils[i] = apply_branch(legal[i]);
                node_u += strat[i] * utils[i];
            }
            CFRNodeV4& nd = lmap[key];
            for (int i = 0; i < n_acts; ++i) {
                float r_new = nd.regret_sum[i] + static_cast<float>(utils[i] - node_u);
                nd.regret_sum[i] = (r_new > 0.0f) ? r_new : 0.0f;
            }
            return node_u;
        } else {
            float w = static_cast<float>(iter_weight);
            for (int i = 0; i < n_acts; ++i) {
                node.strategy_sum[i] += w * static_cast<float>(strat[i]);
            }
            double rv = rng.next_double();
            double cum = 0.0;
            int chosen = legal[n_acts - 1];
            for (int i = 0; i < n_acts; ++i) {
                cum += strat[i];
                if (rv <= cum) {
                    chosen = legal[i];
                    break;
                }
            }
            return apply_branch(chosen);
        }
    }

    static void run_worker_iters(
        std::unordered_map<uint64_t, CFRNodeV4>& lmap,
        int64_t my_iters,
        int64_t my_start_iter,
        FastRng& rng
    ) {
        int deck[52];
        for (int i = 0; i < 52; ++i) deck[i] = i;

        for (int64_t it = 1; it <= my_iters; ++it) {
            for (int k = 0; k < 9; ++k) {
                int j = k + rng.next_int(52 - k);
                std::swap(deck[k], deck[j]);
            }
            int p0_0 = deck[0], p0_1 = deck[1];
            int p1_0 = deck[2], p1_1 = deck[3];
            const int* board = deck + 4;

            BoardMeta m_fl = compute_board_meta(board, 3);
            BoardMeta m_tu = compute_board_meta(board, 4);
            BoardMeta m_ri = compute_board_meta(board, 5);

            int buckets[2][4];
            buckets[0][0] = preflop_exact_169(p0_0, p0_1);
            buckets[1][0] = preflop_exact_169(p1_0, p1_1);
            buckets[0][1] = postflop_bucket_2d_64(p0_0, p0_1, board, m_fl);
            buckets[1][1] = postflop_bucket_2d_64(p1_0, p1_1, board, m_fl);
            buckets[0][2] = postflop_bucket_2d_64(p0_0, p0_1, board, m_tu);
            buckets[1][2] = postflop_bucket_2d_64(p1_0, p1_1, board, m_tu);
            buckets[0][3] = postflop_bucket_2d_64(p0_0, p0_1, board, m_ri);
            buckets[1][3] = postflop_bucket_2d_64(p1_0, p1_1, board, m_ri);

            int textures[4] = {0, m_fl.tex_bucket, m_tu.tex_bucket, m_ri.tex_bucket};

            uint32_t s0 = evaluate_7(p0_0, p0_1, board[0], board[1], board[2], board[3], board[4]);
            uint32_t s1 = evaluate_7(p1_0, p1_1, board[0], board[1], board[2], board[3], board[4]);
            int winner_p0 = (s0 > s1) ? 1 : (s1 > s0 ? -1 : 0);

            // Linear CFR weight (scaled down to keep float precision clean over 100M+ hands)
            double weight = static_cast<double>(my_start_iter + it) * 1e-4;
            for (int trav = 0; trav < 2; ++trav) {
                cfr_traverse_v4(
                    lmap, rng, trav, weight, buckets, textures, winner_p0,
                    0, 0, STACK_SIZE - 1, STACK_SIZE - 2, 1, 2, 3, 0, 0u, 0, 0, 0
                );
            }
        }
    }

    void compute_convergence(const std::unordered_map<uint64_t, std::array<double, 5>>& prev_sample) {
        if (nodes.empty()) {
            avg_regret = 0.0;
            strategy_delta = 0.0;
            return;
        }
        double denom = static_cast<double>(std::max<int64_t>(1, total_iterations));
        double total_r = 0.0;
        for (const auto& kv : nodes) {
            const auto& nd = kv.second;
            double nr = 0.0;
            for (int a = 0; a < nd.n_acts; ++a) {
                if (nd.regret_sum[a] > 0.0f) nr += static_cast<double>(nd.regret_sum[a]);
            }
            total_r += nr / denom;
        }
        avg_regret = total_r / static_cast<double>(nodes.size());

        if (!prev_sample.empty()) {
            double dsum = 0.0;
            int cnt = 0;
            double new_p[5];
            for (const auto& kv : prev_sample) {
                auto it = nodes.find(kv.first);
                if (it != nodes.end()) {
                    it->second.get_average_strategy(new_p);
                    double tv = 0.0;
                    for (int a = 0; a < it->second.n_acts; ++a) {
                        tv += std::abs(kv.second[a] - new_p[a]);
                    }
                    dsum += tv * 0.5;
                    ++cnt;
                }
            }
            strategy_delta = (cnt > 0) ? (dsum / cnt) : 0.0;
        } else {
            strategy_delta = 0.0;
        }
    }
};

// Thread-safe global in-memory cache for sub-microsecond live blueprint queries
inline CppMCCFRV4Trainer& global_v4_store() {
    static CppMCCFRV4Trainer inst;
    return inst;
}

inline std::mutex& global_v4_mutex() {
    static std::mutex m;
    return m;
}

} // namespace poker_cpp
