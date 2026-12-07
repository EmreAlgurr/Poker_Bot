#pragma once

#include "eval.hpp"
#include "mccfr_engine.hpp"
#include "mccfr_v4.hpp"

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

// v5 Native 6-Max Pluribus-Class packed uint64_t infoset key (41 bits, zero allocations!):
// bits  0..1  : street (0=pre, 1=flop, 2=turn, 3=river)
// bits  2..4  : pos (0=UTG, 1=HJ, 2=CO, 3=BTN, 4=SB, 5=BB)
// bits  5..6  : active_bucket (0=2p HU, 1=3-way, 2=4+ way)
// bits  7..14 : bucket (8 bits: 0..168 exact preflop, 0..63 2D postflop)
// bits 15..16 : tex (0..3)
// bits 17..18 : spr_bucket (0=short <3, 1=med 3..8, 2=deep >8)
// bits 19..20 : pot_type (0=unopened/checked, 1=facing 1 bet/open, 2=3-bet/re-raise, 3=4-bet+/all-in)
// bits 21..25 : legal_mask (5 bits: f=1, c=2, m=4, l=8, a=16)
// bits 26..28 : hist_len (0..4)
// bits 29..40 : 4 history chars packed 3 bits each
inline uint64_t pack_v5_6max_key(
    int street,
    int pos,
    int active_bucket,
    int bucket,
    int tex,
    int spr_bucket,
    int pot_type,
    uint32_t legal_mask,
    uint32_t hist_packed,
    int hist_len
) {
    return (static_cast<uint64_t>(street & 3))
         | (static_cast<uint64_t>(pos & 7) << 2)
         | (static_cast<uint64_t>(active_bucket & 3) << 5)
         | (static_cast<uint64_t>(bucket & 255) << 7)
         | (static_cast<uint64_t>(tex & 3) << 15)
         | (static_cast<uint64_t>(spr_bucket & 3) << 17)
         | (static_cast<uint64_t>(pot_type & 3) << 19)
         | (static_cast<uint64_t>(legal_mask & 31) << 21)
         | (static_cast<uint64_t>(hist_len & 7) << 26)
         | (static_cast<uint64_t>(hist_packed & 0xFFFu) << 29);
}

inline int active_players_bucket(int n_active) {
    if (n_active <= 2) return 0;
    if (n_active == 3) return 1;
    return 2;
}

class CppMCCFR6MaxV5Trainer {
public:
    static constexpr int NUM_SEATS = 6;   // 0=UTG, 1=HJ, 2=CO, 3=BTN, 4=SB, 5=BB
    static constexpr int STACK_SIZE = 200; // 100 BB (SB=1, BB=2)
    static constexpr uint32_t CKPT_MAGIC = 0x504B4335u; // "PKC5"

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

        int64_t chunk_size = std::min<int64_t>(iterations, 3000000LL);
        if (chunk_size < 100000LL) chunk_size = iterations;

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
                for (const auto& kv : nodes) {
                    CFRNodeV4 copy = kv.second;
                    for (int a = 0; a < 5; ++a) copy.strategy_sum[a] = 0.0f;
                    lmap.emplace(kv.first, copy);
                }

                int64_t my_start = tid * per_thread;
                int64_t my_end = std::min<int64_t>(this_chunk, my_start + per_thread);
                int64_t my_iters = std::max<int64_t>(0, my_end - my_start);
                FastRng rng(seed ^ (0x94D049BB133111EBULL * static_cast<uint64_t>(tid + 1 + chunk_idx * 41)));
                run_worker_iters(lmap, my_iters, base_iter + my_start, rng);
            }

            // Merge thread-local tables cleanly:
            // Each worker started from global regrets, so averaging across workers gives
            // exact parallel regret accumulation without doubling!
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

            // Mild DCFR positive-regret discount across chunks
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
        int pos,
        int active_bucket,
        int bucket,
        int tex,
        int spr_bucket,
        int pot_type,
        uint32_t legal_mask,
        uint32_t hist_packed,
        int hist_len
    ) const {
        V4QueryResult qr{};
        if (nodes.empty()) return qr;

        // 1. Exact lookup
        uint64_t k = pack_v5_6max_key(street, pos, active_bucket, bucket, tex, spr_bucket, pot_type, legal_mask, hist_packed, hist_len);
        auto it = nodes.find(k);
        if (it != nodes.end()) {
            fill_query_result(qr, it->second, 1);
            return qr;
        }

        // 2. Fallback: relax SPR bucket
        for (int s = 0; s < 3; ++s) {
            if (s == spr_bucket) continue;
            uint64_t k2 = pack_v5_6max_key(street, pos, active_bucket, bucket, tex, s, pot_type, legal_mask, hist_packed, hist_len);
            auto it2 = nodes.find(k2);
            if (it2 != nodes.end()) {
                fill_query_result(qr, it2->second, 2);
                return qr;
            }
        }

        // 3. Fallback: relax history suffix
        if (hist_len > 0) {
            uint64_t k3 = pack_v5_6max_key(street, pos, active_bucket, bucket, tex, spr_bucket, pot_type, legal_mask, 0u, 0);
            auto it3 = nodes.find(k3);
            if (it3 != nodes.end()) {
                fill_query_result(qr, it3->second, 2);
                return qr;
            }
        }

        // 4. Fallback: relax draw tier on postflop
        if (street > 0 && (bucket & 3) != 0) {
            uint64_t k4 = pack_v5_6max_key(street, pos, active_bucket, bucket & ~3, tex, spr_bucket, pot_type, legal_mask, 0u, 0);
            auto it4 = nodes.find(k4);
            if (it4 != nodes.end()) {
                fill_query_result(qr, it4->second, 2);
                return qr;
            }
        }

        return qr;
    }

private:
    struct State6Max {
        int street;
        int actor;
        int stacks[6];
        int bets[6];
        int contrib[6];
        uint8_t folded[6];
        uint8_t acted[6];
        int pot;
        int current_bet;
        int raises_on_street;
        int pot_type;
        uint32_t hist_pack;
        int hist_len;
    };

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

    static inline int count_live(const State6Max& st) {
        int c = 0;
        for (int i = 0; i < 6; ++i) if (!st.folded[i]) ++c;
        return c;
    }

    static inline int count_can_act(const State6Max& st) {
        int c = 0;
        for (int i = 0; i < 6; ++i) if (!st.folded[i] && st.stacks[i] > 0) ++c;
        return c;
    }

    static inline double eval_showdown_6max(const State6Max& st, int traverser, const uint32_t evals[6]) {
        if (st.folded[traverser]) return -static_cast<double>(st.contrib[traverser]);

        // Exact multiway winner evaluation (fast main-pot + effective stack approximation for MCCFR speed)
        uint32_t best = 0;
        int winners = 0;
        for (int i = 0; i < 6; ++i) {
            if (st.folded[i]) continue;
            if (evals[i] > best) {
                best = evals[i];
                winners = 1;
            } else if (evals[i] == best) {
                ++winners;
            }
        }
        if (evals[traverser] == best && winners > 0) {
            return (static_cast<double>(st.pot) / static_cast<double>(winners)) - static_cast<double>(st.contrib[traverser]);
        }
        return -static_cast<double>(st.contrib[traverser]);
    }

    static inline int find_next_actor(const State6Max& st, int from_seat) {
        for (int off = 1; off <= 6; ++off) {
            int nxt = (from_seat + off) % 6;
            if (st.folded[nxt] || st.stacks[nxt] <= 0) continue;
            if (!st.acted[nxt] || st.bets[nxt] < st.current_bet) {
                return nxt;
            }
        }
        return -1;
    }

    static inline int first_postflop_actor(const State6Max& st) {
        // Postflop order in 6-Max: SB(4) -> BB(5) -> UTG(0) -> HJ(1) -> CO(2) -> BTN(3)
        static constexpr int ORDER[6] = {4, 5, 0, 1, 2, 3};
        for (int i = 0; i < 6; ++i) {
            int s = ORDER[i];
            if (!st.folded[s] && st.stacks[s] > 0) return s;
        }
        return -1;
    }

    static inline int bet_target_6max(int act, const State6Max& st, int to_call) {
        int a = st.actor;
        int my_stack = st.stacks[a];
        if (act == 4) {
            if (st.street == 0) return my_stack;
            int ob = to_call + static_cast<int>((st.pot + to_call) * 1.50);
            return std::min(my_stack, std::max(to_call + 4, ob));
        }
        int target = 0;
        if (st.street == 0) {
            if (st.raises_on_street == 0) {
                // Unopened pot: m = 2.5x BB (5), l = 3.5x BB (7)
                target = ((act == 2) ? 5 : 7) - st.bets[a];
            } else {
                // 3-bet / 4-bet sizing
                double mult = (act == 2) ? 2.8 : 3.6;
                target = to_call + std::max(4, static_cast<int>(st.current_bet * (mult - 1.0)));
            }
        } else {
            double frac = (act == 2) ? 0.33 : 0.75;
            target = to_call + std::max(2, static_cast<int>((st.pot + to_call) * frac));
        }
        return std::min(my_stack, std::max(to_call + 2, target));
    }

    static double cfr_traverse_6max(
        std::unordered_map<uint64_t, CFRNodeV4>& lmap,
        FastRng& rng,
        int traverser,
        double iter_weight,
        const int buckets[6][4],
        const int textures[4],
        const uint32_t evals[6],
        const State6Max& st
    ) {
        int live = count_live(st);
        if (live <= 1) {
            if (st.folded[traverser]) return -static_cast<double>(st.contrib[traverser]);
            return static_cast<double>(st.pot - st.contrib[traverser]);
        }

        int actor = st.actor;
        int to_call = std::max(0, st.current_bet - st.bets[actor]);
        int my_stack = st.stacks[actor];

        uint8_t legal[5];
        int n_acts = 0;
        uint32_t lmask = 0;
        if (to_call > 0) {
            legal[n_acts++] = 0; lmask |= 1u;
            legal[n_acts++] = 1; lmask |= 2u;
        } else {
            legal[n_acts++] = 1; lmask |= 2u;
        }

        int max_raises = (st.street == 0) ? 3 : 2;
        if (my_stack > to_call && count_can_act(st) >= 2 && st.raises_on_street < max_raises) {
            int rem = my_stack - to_call;
            if (rem <= static_cast<int>(st.pot * 0.45) + 4) {
                legal[n_acts++] = 4; lmask |= 16u;
            } else {
                legal[n_acts++] = 2; lmask |= 4u;
                legal[n_acts++] = 3; lmask |= 8u;
                if (rem >= static_cast<int>(st.pot * 1.1) || st.street == 3) {
                    legal[n_acts++] = 4; lmask |= 16u;
                }
            }
        }

        int spr_b = compute_spr_bucket(my_stack, st.pot);
        int ab = active_players_bucket(live);
        uint64_t key = pack_v5_6max_key(
            st.street, actor, ab, buckets[actor][st.street], textures[st.street],
            spr_b, st.pot_type, lmask, st.hist_pack, st.hist_len
        );

        auto& node = lmap[key];
        if (node.n_acts == 0) {
            node.n_acts = static_cast<uint8_t>(n_acts);
            for (int i = 0; i < n_acts; ++i) node.acts[i] = legal[i];
        }

        double strat[5];
        node.get_strategy(strat);

        auto apply_act = [&](int act) -> double {
            State6Max ns = st;
            ns.acted[actor] = 1;
            if (act == 0) {
                ns.folded[actor] = 1;
            } else if (act == 1) {
                int add = std::min(to_call, my_stack);
                ns.stacks[actor] -= add;
                ns.bets[actor] += add;
                ns.contrib[actor] += add;
                ns.pot += add;
                ns.hist_pack = push_hist(ns.hist_pack, ns.hist_len, 1);
            } else {
                int add = bet_target_6max(act, st, to_call);
                ns.stacks[actor] -= add;
                ns.bets[actor] += add;
                ns.contrib[actor] += add;
                ns.pot += add;
                if (ns.bets[actor] > ns.current_bet) {
                    ns.current_bet = ns.bets[actor];
                    ns.raises_on_street += 1;
                    ns.pot_type = std::min(3, ns.pot_type + 1);
                }
                ns.hist_pack = push_hist(ns.hist_pack, ns.hist_len, act);
            }

            if (count_live(ns) <= 1) {
                if (ns.folded[traverser]) return -static_cast<double>(ns.contrib[traverser]);
                return static_cast<double>(ns.pot - ns.contrib[traverser]);
            }

            int nxt = find_next_actor(ns, actor);
            if (nxt >= 0) {
                ns.actor = nxt;
                return cfr_traverse_6max(lmap, rng, traverser, iter_weight, buckets, textures, evals, ns);
            }

            // Street closed -> advance street or showdown
            if (ns.street == 3 || count_can_act(ns) < 2) {
                return eval_showdown_6max(ns, traverser, evals);
            }

            ns.street += 1;
            for (int i = 0; i < 6; ++i) {
                ns.bets[i] = 0;
                ns.acted[i] = 0;
            }
            ns.current_bet = 0;
            ns.raises_on_street = 0;
            ns.hist_pack = 0;
            ns.hist_len = 0;
            int first = first_postflop_actor(ns);
            if (first < 0) return eval_showdown_6max(ns, traverser, evals);
            ns.actor = first;
            return cfr_traverse_6max(lmap, rng, traverser, iter_weight, buckets, textures, evals, ns);
        };

        if (actor == traverser) {
            double utils[5];
            double node_u = 0.0;
            for (int i = 0; i < n_acts; ++i) {
                utils[i] = apply_act(legal[i]);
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
            return apply_act(chosen);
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
            // Partial Fisher-Yates for 17 cards (6 players x 2 + 5 board)
            for (int k = 0; k < 17; ++k) {
                int j = k + rng.next_int(52 - k);
                std::swap(deck[k], deck[j]);
            }
            const int* board = deck + 12;
            BoardMeta m_fl = compute_board_meta(board, 3);
            BoardMeta m_tu = compute_board_meta(board, 4);
            BoardMeta m_ri = compute_board_meta(board, 5);
            int textures[4] = {0, m_fl.tex_bucket, m_tu.tex_bucket, m_ri.tex_bucket};

            int buckets[6][4];
            uint32_t evals[6];
            for (int p = 0; p < 6; ++p) {
                int c0 = deck[p * 2];
                int c1 = deck[p * 2 + 1];
                buckets[p][0] = preflop_exact_169(c0, c1);
                buckets[p][1] = postflop_bucket_2d_64(c0, c1, board, m_fl);
                buckets[p][2] = postflop_bucket_2d_64(c0, c1, board, m_tu);
                buckets[p][3] = postflop_bucket_2d_64(c0, c1, board, m_ri);
                evals[p] = evaluate_7(c0, c1, board[0], board[1], board[2], board[3], board[4]);
            }

            State6Max root{};
            root.street = 0;
            root.actor = 0; // UTG acts first preflop!
            for (int p = 0; p < 6; ++p) {
                root.stacks[p] = STACK_SIZE;
                root.bets[p] = 0;
                root.contrib[p] = 0;
                root.folded[p] = 0;
                root.acted[p] = 0;
            }
            // SB (4) posts 1, BB (5) posts 2
            root.stacks[4] -= 1; root.bets[4] = 1; root.contrib[4] = 1;
            root.stacks[5] -= 2; root.bets[5] = 2; root.contrib[5] = 2;
            root.pot = 3;
            root.current_bet = 2;
            root.raises_on_street = 0;
            root.pot_type = 0;
            root.hist_pack = 0;
            root.hist_len = 0;

            double weight = static_cast<double>(my_start_iter + it) * 1e-4;
            // Pluribus-style rotating traverser across all 6 seats
            int trav = static_cast<int>((my_start_iter + it) % 6);
            cfr_traverse_6max(lmap, rng, trav, weight, buckets, textures, evals, root);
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

inline CppMCCFR6MaxV5Trainer& global_v5_6max_store() {
    static CppMCCFR6MaxV5Trainer inst;
    return inst;
}

inline std::mutex& global_v5_6max_mutex() {
    static std::mutex m;
    return m;
}

} // namespace poker_cpp
