#pragma once

#include "eval.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <omp.h>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace poker_cpp {

// Fast xorshift64* PRNG (thread-local, zero contention)
struct FastRng {
    uint64_t state;
    explicit FastRng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    inline int next_int(int bound) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
    inline double next_double() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// Action codes in blueprint tree: 0='f', 1='c', 2='m', 3='l', 4='a'
static constexpr char ACT_CHARS[5] = {'f', 'c', 'm', 'l', 'a'};

// Packed uint64_t infoset key layout (zero string allocations during traversal!):
// bits  0..1  : street (0..3)
// bit   2     : role (0..1)
// bits  3..6  : bucket (0..15)
// bits  7..8  : tex (0..3)
// bits  9..10 : prior_agg (0..2)
// bits 11..15 : legal_mask (5 bits: f=1, c=2, m=4, l=8, a=16)
// bits 16..18 : hist_len (0..4)
// bits 19..30 : 4 history chars packed 3 bits each (0..4)
inline uint64_t pack_infoset_key(
    int street,
    int role,
    int bucket,
    int tex,
    int prior_agg,
    uint32_t legal_mask,
    uint32_t hist_packed,
    int hist_len
) {
    return (static_cast<uint64_t>(street & 3))
         | (static_cast<uint64_t>(role & 1) << 2)
         | (static_cast<uint64_t>(bucket & 15) << 3)
         | (static_cast<uint64_t>(tex & 3) << 7)
         | (static_cast<uint64_t>(prior_agg & 3) << 9)
         | (static_cast<uint64_t>(legal_mask & 31) << 11)
         | (static_cast<uint64_t>(hist_len & 7) << 16)
         | (static_cast<uint64_t>(hist_packed & 0xFFFu) << 19);
}

inline uint32_t push_hist(uint32_t hist_packed, int& hist_len, int act_code) {
    if (hist_len < 4) {
        uint32_t res = hist_packed | (static_cast<uint32_t>(act_code & 7) << (hist_len * 3));
        ++hist_len;
        return res;
    }
    // Keep last 4 actions (shift right by 3 bits, insert at slot 3)
    return ((hist_packed >> 3) & 0x1FFu) | (static_cast<uint32_t>(act_code & 7) << 9);
}

inline std::string unpack_infoset_key(uint64_t key) {
    int street = static_cast<int>(key & 3);
    int role = static_cast<int>((key >> 2) & 1);
    int bucket = static_cast<int>((key >> 3) & 15);
    int tex = static_cast<int>((key >> 7) & 3);
    int prior_agg = static_cast<int>((key >> 9) & 3);
    uint32_t lmask = static_cast<uint32_t>((key >> 11) & 31);
    int hlen = static_cast<int>((key >> 16) & 7);
    uint32_t hpack = static_cast<uint32_t>((key >> 19) & 0xFFFu);

    std::string hist;
    hist.reserve(4);
    for (int i = 0; i < hlen; ++i) {
        int code = static_cast<int>((hpack >> (i * 3)) & 7);
        if (code >= 0 && code < 5) hist.push_back(ACT_CHARS[code]);
    }
    std::string legal;
    legal.reserve(5);
    for (int a = 0; a < 5; ++a) {
        if (lmask & (1u << a)) legal.push_back(ACT_CHARS[a]);
    }

    char buf[96];
    std::snprintf(
        buf, sizeof(buf),
        "s%d|r%d|b%d|t%d|a%d|h%s|l%s",
        street, role, bucket, tex, prior_agg, hist.c_str(), legal.c_str()
    );
    return std::string(buf);
}

struct CFRNode {
    uint8_t n_acts = 0;
    uint8_t acts[5] = {0};
    double regret_sum[5] = {0.0};
    double strategy_sum[5] = {0.0};

    inline void get_strategy(double* out) const {
        double pos = 0.0;
        for (int i = 0; i < n_acts; ++i) {
            if (regret_sum[i] > 0.0) pos += regret_sum[i];
        }
        if (pos > 0.0) {
            double inv = 1.0 / pos;
            for (int i = 0; i < n_acts; ++i) {
                out[i] = (regret_sum[i] > 0.0) ? (regret_sum[i] * inv) : 0.0;
            }
        } else {
            double u = 1.0 / n_acts;
            for (int i = 0; i < n_acts; ++i) out[i] = u;
        }
    }

    inline void get_average_strategy(double* out) const {
        double s = 0.0;
        for (int i = 0; i < n_acts; ++i) s += strategy_sum[i];
        if (s > 1e-12) {
            double inv = 1.0 / s;
            for (int i = 0; i < n_acts; ++i) out[i] = strategy_sum[i] * inv;
        } else {
            double u = 1.0 / n_acts;
            for (int i = 0; i < n_acts; ++i) out[i] = u;
        }
    }
};

struct TrainHistoryEntry {
    int64_t total_iterations;
    int infosets;
    double avg_regret;
    double strategy_delta;
};

struct MCCFRTrainStats {
    int64_t total_iterations = 0;
    int64_t iterations_added = 0;
    int infosets = 0;
    double avg_regret = 0.0;
    double strategy_delta = 0.0;
    double elapsed_seconds = 0.0;
    int threads_used = 1;
};

class CppMCCFRTrainer {
public:
    static constexpr int STACK_SIZE = 200; // 100 BB (SB=1, BB=2)
    static constexpr uint32_t CKPT_MAGIC = 0x504B4333u; // "PKC3"

    std::unordered_map<uint64_t, CFRNode> nodes;
    int64_t total_iterations = 0;
    double avg_regret = 0.0;
    double strategy_delta = 0.0;
    std::vector<TrainHistoryEntry> history;

    bool load_checkpoint(const char* path) {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;

        uint32_t magic = 0;
        f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (magic != CKPT_MAGIC) return false;

        f.read(reinterpret_cast<char*>(&total_iterations), sizeof(total_iterations));
        f.read(reinterpret_cast<char*>(&avg_regret), sizeof(avg_regret));
        f.read(reinterpret_cast<char*>(&strategy_delta), sizeof(strategy_delta));

        uint32_t h_len = 0;
        f.read(reinterpret_cast<char*>(&h_len), sizeof(h_len));
        history.resize(h_len);
        if (h_len > 0) {
            f.read(reinterpret_cast<char*>(history.data()), sizeof(TrainHistoryEntry) * h_len);
        }

        uint32_t n_nodes = 0;
        f.read(reinterpret_cast<char*>(&n_nodes), sizeof(n_nodes));
        nodes.clear();
        nodes.reserve(static_cast<size_t>(n_nodes * 1.3));
        for (uint32_t i = 0; i < n_nodes; ++i) {
            uint64_t key = 0;
            CFRNode nd{};
            f.read(reinterpret_cast<char*>(&key), sizeof(key));
            f.read(reinterpret_cast<char*>(&nd), sizeof(CFRNode));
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

        uint32_t h_len = static_cast<uint32_t>(history.size());
        f.write(reinterpret_cast<const char*>(&h_len), sizeof(h_len));
        if (h_len > 0) {
            f.write(reinterpret_cast<const char*>(history.data()), sizeof(TrainHistoryEntry) * h_len);
        }

        uint32_t n_nodes = static_cast<uint32_t>(nodes.size());
        f.write(reinterpret_cast<const char*>(&n_nodes), sizeof(n_nodes));
        for (const auto& kv : nodes) {
            f.write(reinterpret_cast<const char*>(&kv.first), sizeof(uint64_t));
            f.write(reinterpret_cast<const char*>(&kv.second), sizeof(CFRNode));
        }
        f.close();
        if (!f.good()) return false;
        std::remove(path);
        return std::rename(tmp.c_str(), path) == 0;
    }

    bool export_blueprint_json(const char* path) const {
        std::string tmp = std::string(path) + ".tmp";
        std::ofstream f(tmp, std::ios::trunc);
        if (!f.is_open()) return false;

        f << "{\"version\":3,\"algorithm\":\"C++20 OpenMP DCFR/MCCFR+ (16-Bucket v3)\","
          << "\"total_iterations\":" << total_iterations
          << ",\"infosets\":" << nodes.size()
          << ",\"avg_regret\":" << std::fixed << std::setprecision(6) << avg_regret
          << ",\"strategy_delta\":" << std::fixed << std::setprecision(6) << strategy_delta
          << ",\"training_history\":[";

        for (size_t i = 0; i < history.size(); ++i) {
            if (i > 0) f << ",";
            const auto& h = history[i];
            f << "{\"timestamp\":\"cpp-v3\",\"total_iterations\":" << h.total_iterations
              << ",\"infosets\":" << h.infosets
              << ",\"avg_regret\":" << std::fixed << std::setprecision(6) << h.avg_regret
              << ",\"strategy_delta\":" << std::fixed << std::setprecision(6) << h.strategy_delta << "}";
        }
        f << "],\"strategies\":{";

        bool first = true;
        double avg[5];
        for (const auto& kv : nodes) {
            if (!first) f << ",";
            first = false;
            std::string kstr = unpack_infoset_key(kv.first);
            const CFRNode& nd = kv.second;
            nd.get_average_strategy(avg);
            f << "\"" << kstr << "\":{";
            for (int a = 0; a < nd.n_acts; ++a) {
                if (a > 0) f << ",";
                f << "\"" << ACT_CHARS[nd.acts[a]] << "\":" << std::fixed << std::setprecision(4) << avg[a];
            }
            f << "}";
        }
        f << "}}";
        f.close();
        if (!f.good()) return false;
        std::remove(path);
        return std::rename(tmp.c_str(), path) == 0;
    }

    MCCFRTrainStats train_parallel(
        int64_t iterations,
        int num_threads,
        uint64_t base_seed,
        void (*progress_cb)(int64_t done, int64_t total, int infosets) = nullptr
    ) {
        auto t0 = std::chrono::steady_clock::now();
        if (num_threads <= 0) num_threads = omp_get_max_threads();
        num_threads = std::max(1, std::min(num_threads, 16));

        // Capture previous average strategies for delta tracking
        std::unordered_map<uint64_t, std::array<double, 5>> prev_avgs;
        prev_avgs.reserve(nodes.size());
        for (const auto& kv : nodes) {
            std::array<double, 5> arr{};
            kv.second.get_average_strategy(arr.data());
            prev_avgs.emplace(kv.first, arr);
        }

        // Frequent sync rounds (~32,000 iters per round) prevents stale-regret overshoot!
        int64_t batch_size = std::max<int64_t>(16000, std::min<int64_t>(48000, iterations / 4));
        if (batch_size <= 0) batch_size = iterations;
        int64_t done_total = 0;
        double merge_scale = 1.0 / std::sqrt(static_cast<double>(num_threads));

        while (done_total < iterations) {
            int64_t round_iters = std::min(batch_size, iterations - done_total);
            int active_threads = (round_iters < 8000) ? 1 : num_threads;

            std::vector<std::unordered_map<uint64_t, CFRNode>> local_maps(active_threads);
            int64_t cur_base_iter = total_iterations;

            #pragma omp parallel num_threads(active_threads)
            {
                int tid = omp_get_thread_num();
                int64_t per_t = round_iters / active_threads;
                int64_t rem = round_iters % active_threads;
                int64_t my_iters = per_t + (tid < rem ? 1 : 0);
                int64_t my_start = cur_base_iter + tid * per_t + std::min<int64_t>(tid, rem);

                auto& lmap = local_maps[tid];
                lmap = nodes; // copy snapshot into thread-local map (fast ~2-3ms)

                FastRng rng(base_seed ^ (static_cast<uint64_t>(done_total + 1) * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(tid + 1) * 0xBF58476D1CE4E5B9ULL));
                run_worker_iters(lmap, my_iters, my_start, rng);
            }

            // Merge deltas back into global map with sqrt(T) regret damping to eliminate overshoot!
            merge_worker_maps(local_maps, merge_scale);

            total_iterations += round_iters;
            done_total += round_iters;

            if (progress_cb) {
                progress_cb(done_total, iterations, static_cast<int>(nodes.size()));
            }
        }

        compute_convergence(prev_avgs);
        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();

        MCCFRTrainStats st;
        st.total_iterations = total_iterations;
        st.iterations_added = iterations;
        st.infosets = static_cast<int>(nodes.size());
        st.avg_regret = avg_regret;
        st.strategy_delta = strategy_delta;
        st.elapsed_seconds = elapsed;
        st.threads_used = num_threads;
        return st;
    }

private:
    void merge_worker_maps(
        const std::vector<std::unordered_map<uint64_t, CFRNode>>& local_maps,
        double regret_scale
    ) {
        // Snapshot pre-round regrets & strategy sums for existing keys
        std::unordered_map<uint64_t, CFRNode> snap = nodes;

        for (const auto& lmap : local_maps) {
            for (const auto& kv : lmap) {
                auto sit = snap.find(kv.first);
                if (sit == snap.end()) {
                    auto nit = nodes.find(kv.first);
                    if (nit == nodes.end()) {
                        CFRNode nd = kv.second;
                        for (int a = 0; a < nd.n_acts; ++a) {
                            nd.regret_sum[a] = std::max(0.0, nd.regret_sum[a] * regret_scale);
                        }
                        nodes.emplace(kv.first, nd);
                    } else {
                        for (int a = 0; a < nit->second.n_acts; ++a) {
                            nit->second.regret_sum[a] = std::max(
                                0.0, nit->second.regret_sum[a] + kv.second.regret_sum[a] * regret_scale
                            );
                            nit->second.strategy_sum[a] += kv.second.strategy_sum[a];
                        }
                    }
                } else {
                    auto& dst = nodes[kv.first];
                    const auto& base = sit->second;
                    for (int a = 0; a < dst.n_acts; ++a) {
                        double dr = (kv.second.regret_sum[a] - base.regret_sum[a]) * regret_scale;
                        double ds = kv.second.strategy_sum[a] - base.strategy_sum[a];
                        dst.regret_sum[a] = std::max(0.0, dst.regret_sum[a] + dr);
                        dst.strategy_sum[a] += ds;
                    }
                }
            }
        }
    }

    static inline int get_legal_acts(
        int to_call, int actor_stack, int other_stack, int raises_on_street,
        uint8_t* out_acts, uint32_t& out_mask
    ) {
        int n = 0;
        out_mask = 0;
        if (to_call > 0) {
            out_acts[n++] = 0; // f
            out_mask |= (1u << 0);
        }
        out_acts[n++] = 1; // c
        out_mask |= (1u << 1);

        if (raises_on_street < 2 && actor_stack > to_call && other_stack > 0) {
            out_acts[n++] = 2; // m
            out_mask |= (1u << 2);
            out_acts[n++] = 3; // l
            out_mask |= (1u << 3);
            if (raises_on_street == 1 || actor_stack <= 60) {
                out_acts[n++] = 4; // a
                out_mask |= (1u << 4);
            }
        }
        return n;
    }

    static inline int bet_target(
        int act, int street, int pot, int to_call, int actor_bet, int actor_stack, int other_stack
    ) {
        int max_add = std::min(actor_stack, to_call + other_stack);
        if (act == 4) return max_add;
        int pot_after = pot + to_call;
        int target_add = 0;
        if (street == 0 && actor_bet <= 2 && to_call <= 2) {
            target_add = (act == 2) ? 4 : 6;
        } else {
            double frac = (act == 2) ? 0.50 : 1.00;
            target_add = to_call + std::max(2, static_cast<int>(pot_after * frac));
        }
        return std::min(max_add, std::max(to_call + 2, target_add));
    }

    static double cfr_traverse(
        std::unordered_map<uint64_t, CFRNode>& lmap,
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
        int my_bet = (actor == 0) ? bet0 : bet1;
        int opp_bet = (actor == 0) ? bet1 : bet0;
        int my_stack = (actor == 0) ? stack0 : stack1;
        int opp_stack = (actor == 0) ? stack1 : stack0;
        int to_call = std::max(0, opp_bet - my_bet);

        uint8_t legal[5];
        uint32_t lmask = 0;
        int n_acts = get_legal_acts(to_call, my_stack, opp_stack, raises_on_street, legal, lmask);

        uint64_t key = pack_infoset_key(
            street, actor, buckets[actor][street], textures[street], prior_agg, lmask, hist_pack, hist_len
        );

        auto it = lmap.find(key);
        if (it == lmap.end()) {
            CFRNode nd{};
            nd.n_acts = static_cast<uint8_t>(n_acts);
            for (int i = 0; i < n_acts; ++i) nd.acts[i] = legal[i];
            it = lmap.emplace(key, nd).first;
        }
        CFRNode& node = it->second;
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
                    return cfr_traverse(
                        lmap, rng, traverser, iter_weight, buckets, textures, winner_p0,
                        street + 1, 1, ns0, ns1, 0, 0, npot, next_agg, 0u, 0, 0, 0
                    );
                }
                int nhlen = hist_len;
                uint32_t nhpack = push_hist(hist_pack, nhlen, 1);
                return cfr_traverse(
                    lmap, rng, traverser, iter_weight, buckets, textures, winner_p0,
                    street, other, ns0, ns1, nb0, nb1, npot, prior_agg, nhpack, nhlen, raises_on_street, acted_count + 1
                );
            }
            // Bet / Raise / All-In
            int add = bet_target(act, street, pot, to_call, my_bet, my_stack, opp_stack);
            int ns0 = stack0 - (actor == 0 ? add : 0);
            int ns1 = stack1 - (actor == 1 ? add : 0);
            int nb0 = bet0 + (actor == 0 ? add : 0);
            int nb1 = bet1 + (actor == 1 ? add : 0);
            int nhlen = hist_len;
            uint32_t nhpack = push_hist(hist_pack, nhlen, act);
            return cfr_traverse(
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
            // Re-lookup in case recursive insertion rehashed lmap
            CFRNode& nd = lmap[key];
            for (int i = 0; i < n_acts; ++i) {
                double r_new = nd.regret_sum[i] + (utils[i] - node_u);
                nd.regret_sum[i] = (r_new > 0.0) ? r_new : 0.0;
            }
            return node_u;
        } else {
            for (int i = 0; i < n_acts; ++i) {
                node.strategy_sum[i] += iter_weight * strat[i];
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
        std::unordered_map<uint64_t, CFRNode>& lmap,
        int64_t my_iters,
        int64_t my_start_iter,
        FastRng& rng
    ) {
        int deck[52];
        for (int i = 0; i < 52; ++i) deck[i] = i;

        for (int64_t it = 1; it <= my_iters; ++it) {
            // Partial Fisher-Yates for 9 cards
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
            buckets[0][0] = preflop_bucket(p0_0, p0_1);
            buckets[1][0] = preflop_bucket(p1_0, p1_1);
            buckets[0][1] = fast_postflop_bucket_with_meta(p0_0, p0_1, board, m_fl);
            buckets[1][1] = fast_postflop_bucket_with_meta(p1_0, p1_1, board, m_fl);
            buckets[0][2] = fast_postflop_bucket_with_meta(p0_0, p0_1, board, m_tu);
            buckets[1][2] = fast_postflop_bucket_with_meta(p1_0, p1_1, board, m_tu);
            buckets[0][3] = fast_postflop_bucket_with_meta(p0_0, p0_1, board, m_ri);
            buckets[1][3] = fast_postflop_bucket_with_meta(p1_0, p1_1, board, m_ri);

            int textures[4] = {0, m_fl.tex_bucket, m_tu.tex_bucket, m_ri.tex_bucket};

            uint32_t s0 = evaluate_7(p0_0, p0_1, board[0], board[1], board[2], board[3], board[4]);
            uint32_t s1 = evaluate_7(p1_0, p1_1, board[0], board[1], board[2], board[3], board[4]);
            int winner_p0 = (s0 > s1) ? 1 : (s1 > s0 ? -1 : 0);

            double weight = static_cast<double>(my_start_iter + it);
            for (int trav = 0; trav < 2; ++trav) {
                cfr_traverse(
                    lmap, rng, trav, weight, buckets, textures, winner_p0,
                    0, 0, STACK_SIZE - 1, STACK_SIZE - 2, 1, 2, 3, 0, 0u, 0, 0, 0
                );
            }
        }
    }

    void compute_convergence(const std::unordered_map<uint64_t, std::array<double, 5>>& prev_avgs) {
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
                if (nd.regret_sum[a] > 0.0) nr += nd.regret_sum[a];
            }
            total_r += nr / denom;
        }
        avg_regret = total_r / static_cast<double>(nodes.size());

        if (!prev_avgs.empty()) {
            double dsum = 0.0;
            int cnt = 0;
            double new_p[5];
            for (const auto& kv : prev_avgs) {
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

        history.push_back({total_iterations, static_cast<int>(nodes.size()), avg_regret, strategy_delta});
        if (history.size() > 50) {
            history.erase(history.begin(), history.begin() + (history.size() - 50));
        }
    }
};

} // namespace poker_cpp
