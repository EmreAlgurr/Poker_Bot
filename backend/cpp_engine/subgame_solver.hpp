#pragma once

#include "eval.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace poker_cpp {

struct SubgameResult {
    double prob_fold = 0.0;
    double prob_call = 0.0;   // check when to_call == 0, call when to_call > 0
    double prob_raise = 0.0;  // total bet/raise/all-in probability
    double ev_fold = 0.0;
    double ev_call = 0.0;
    double ev_raise = 0.0;
    int best_raise_to = 0;    // recommended bet/raise target (added + street_bet)
    double exploitability_pct = 0.0; // exact Nash exploitability in % of pot
    int iterations = 0;
    int active_combos = 0;
    double elapsed_ms = 0.0;
    int valid = 0;
    // Breakdown by sizing (up to 4 bet sizes)
    int num_actions = 0;
    int action_types[8] = {0};     // 0=fold, 1=check/call, 2=bet/raise, 3=all_in
    int action_amounts[8] = {0};   // added chips for that action
    double action_probs[8] = {0};
    double action_evs[8] = {0};
};

// Combo indexing: 0..1325 in lexicographical order of (c1 < c2), c1 in 0..50, c2 in c1+1..51
inline int combo_index(int c1, int c2) {
    if (c1 > c2) std::swap(c1, c2);
    // Sum_{k=0}^{c1-1} (51 - k) + (c2 - c1 - 1)
    return c1 * (103 - c1) / 2 + (c2 - c1 - 1);
}

struct Combo {
    uint8_t c1;
    uint8_t c2;
    uint16_t full_idx;
    uint32_t river_eval; // used on river
};

struct RunoutOrder {
    uint8_t card_a;
    uint8_t card_b; // 255 on Turn (single river card), 0..51 on Flop (turn+river pair)
    std::vector<int> sorted_local_ids; // local combo indices not colliding with runout, sorted by eval asc
    std::vector<uint32_t> sorted_evals;
};

struct SGNode {
    bool is_terminal = false;
    bool is_fold = false;
    int fold_winner = -1; // 0=hero(first-actor/OOP), 1=villain(second-actor/IP)
    int actor = 0;        // 0 or 1
    double inv0 = 0.0;    // chips invested by player 0 since subgame start
    double inv1 = 0.0;    // chips invested by player 1 since subgame start

    // Non-terminal action info
    std::vector<int> act_types;   // 0=fold, 1=check/call, 2=bet/raise, 3=all_in
    std::vector<int> act_added;   // chips added by actor for this action
    std::vector<int> children;    // child node indices

    // Flattened DCFR arrays: size = num_combos * num_actions
    std::vector<float> regret_sum;
    std::vector<float> strategy_sum;
};

class PostflopSubgameSolver {
public:
    SubgameResult solve(
        const int* board,
        int board_len,
        int hero_c1,
        int hero_c2,
        int hero_is_oop, // 1 if hero acts first at root (or is player 0), 0 otherwise
        double pot,
        double eff_stack,
        double to_call,
        int hero_street_bet,
        int min_raise_add,
        const float* range_p0, // size 1326: player 0 (root actor)
        const float* range_p1, // size 1326: player 1 (root opponent)
        int max_iters,
        double target_exploitability_pct,
        const float* leaf_cfv_p0 = nullptr, // optional 64-bucket or 1326-combo neural Turn-continuation CFV for P0
        const float* leaf_cfv_p1 = nullptr, // optional 64-bucket or 1326-combo neural Turn-continuation CFV for P1
        int leaf_cfv_len = 64               // 64 = 2D bucket oracle, 1326 = exact ReBeL-1326 combo oracle
    ) {
        auto t0 = std::chrono::steady_clock::now();
        SubgameResult res{};
        if (board_len != 3 && board_len != 4 && board_len != 5) return res;
        if (pot <= 0.0) pot = 1.0;

        bool on_board[52] = {false};
        for (int i = 0; i < board_len; ++i) {
            if (board[i] >= 0 && board[i] < 52) on_board[board[i]] = true;
        }
        if (hero_c1 > hero_c2) std::swap(hero_c1, hero_c2);
        int hero_full_idx = combo_index(hero_c1, hero_c2);

        // Collect active combos (always include hero combo!)
        std::vector<Combo> combos;
        combos.reserve(512);
        std::vector<double> prior0;
        std::vector<double> prior1;
        prior0.reserve(512);
        prior1.reserve(512);

        int hero_local = -1;
        int idx = 0;
        for (int c1 = 0; c1 < 51; ++c1) {
            for (int c2 = c1 + 1; c2 < 52; ++c2, ++idx) {
                if (on_board[c1] || on_board[c2]) continue;
                float w0 = range_p0 ? std::max(0.0f, range_p0[idx]) : 1.0f;
                float w1 = range_p1 ? std::max(0.0f, range_p1[idx]) : 1.0f;
                bool is_hero = (idx == hero_full_idx);
                if (!is_hero && w0 < 1e-5f && w1 < 1e-5f) continue;
                if (is_hero && w0 < 1e-4f) w0 = 0.05f;
                Combo cb{};
                cb.c1 = static_cast<uint8_t>(c1);
                cb.c2 = static_cast<uint8_t>(c2);
                cb.full_idx = static_cast<uint16_t>(idx);
                if (board_len == 5) {
                    int cards[7] = {c1, c2, board[0], board[1], board[2], board[3], board[4]};
                    cb.river_eval = evaluate_cards(cards, 7);
                } else {
                    cb.river_eval = 0;
                }
                if (is_hero) hero_local = static_cast<int>(combos.size());
                combos.push_back(cb);
                prior0.push_back(static_cast<double>(w0));
                prior1.push_back(static_cast<double>(w1));
            }
        }

        if (hero_local < 0 || combos.size() < 2) return res;

        // Sort combos by river_eval on River so O(N) showdown sweep is trivial
        int N = static_cast<int>(combos.size());
        if (board_len == 5) {
            std::vector<int> perm(N);
            std::iota(perm.begin(), perm.end(), 0);
            std::sort(perm.begin(), perm.end(), [&](int a, int b) {
                return combos[a].river_eval < combos[b].river_eval;
            });
            std::vector<Combo> sc(N);
            std::vector<double> sp0(N), sp1(N);
            int new_hero_local = -1;
            for (int i = 0; i < N; ++i) {
                sc[i] = combos[perm[i]];
                sp0[i] = prior0[perm[i]];
                sp1[i] = prior1[perm[i]];
                if (perm[i] == hero_local) new_hero_local = i;
            }
            combos.swap(sc);
            prior0.swap(sp0);
            prior1.swap(sp1);
            hero_local = new_hero_local;
        }

        // Normalize priors to sum to 1 (keeps float magnitudes clean)
        double s0 = 0.0, s1 = 0.0;
        for (int i = 0; i < N; ++i) { s0 += prior0[i]; s1 += prior1[i]; }
        if (s0 <= 0.0 || s1 <= 0.0) return res;
        for (int i = 0; i < N; ++i) { prior0[i] /= s0; prior1[i] /= s1; }

        // Precompute Z_total (non-colliding deal mass) & hero_opp_mass
        double total_p1 = 1.0;
        double card_p1[52] = {0.0};
        for (int j = 0; j < N; ++j) {
            card_p1[combos[j].c1] += prior1[j];
            card_p1[combos[j].c2] += prior1[j];
        }
        double z_total = 0.0;
        double hero_opp_mass = 0.0;
        for (int i = 0; i < N; ++i) {
            double valid_p1 = total_p1 - card_p1[combos[i].c1] - card_p1[combos[i].c2] + prior1[i];
            if (valid_p1 < 0.0) valid_p1 = 0.0;
            z_total += prior0[i] * valid_p1;
            if (i == hero_local) hero_opp_mass = valid_p1;
        }
        if (z_total <= 1e-12 || hero_opp_mass <= 1e-12) return res;

        // Precompute Turn (all 48 river cards) OR Flop (24 stratified deterministic turn+river runouts)
        std::vector<RunoutOrder> turn_runouts;
        runout_denom_ = 44.0;
        if (board_len == 4) {
            turn_runouts.reserve(48);
            for (int rc = 0; rc < 52; ++rc) {
                if (on_board[rc]) continue;
                RunoutOrder ro;
                ro.card_a = static_cast<uint8_t>(rc);
                ro.card_b = 255;
                ro.sorted_local_ids.reserve(N);
                std::vector<std::pair<uint32_t, int>> tmp;
                tmp.reserve(N);
                for (int i = 0; i < N; ++i) {
                    if (combos[i].c1 == rc || combos[i].c2 == rc) continue;
                    int cards[7] = {combos[i].c1, combos[i].c2, board[0], board[1], board[2], board[3], rc};
                    tmp.emplace_back(evaluate_cards(cards, 7), i);
                }
                std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) {
                    return a.first < b.first;
                });
                ro.sorted_evals.reserve(tmp.size());
                for (const auto& kv : tmp) {
                    ro.sorted_evals.push_back(kv.first);
                    ro.sorted_local_ids.push_back(kv.second);
                }
                turn_runouts.push_back(std::move(ro));
            }
            runout_denom_ = 44.0;
        } else if (board_len == 3) {
            // Deterministic 24 stratified (turn, river) runouts covering ranks & suits evenly
            int rem[49];
            int rem_n = 0;
            for (int c = 0; c < 52; ++c) {
                if (!on_board[c]) rem[rem_n++] = c;
            }
            uint64_t hseed = static_cast<uint64_t>(board[0] * 2704 + board[1] * 52 + board[2] + 1337);
            auto next_u = [&]() -> uint64_t {
                hseed ^= hseed >> 12;
                hseed ^= hseed << 25;
                hseed ^= hseed >> 27;
                return hseed * 0x2545F4914F6CDD1DULL;
            };
            constexpr int NUM_FLOP_RUNOUTS = 24;
            turn_runouts.reserve(NUM_FLOP_RUNOUTS);
            for (int r_idx = 0; r_idx < NUM_FLOP_RUNOUTS; ++r_idx) {
                int i1 = static_cast<int>(next_u() % static_cast<uint64_t>(rem_n));
                int i2 = static_cast<int>(next_u() % static_cast<uint64_t>(rem_n - 1));
                if (i2 >= i1) ++i2;
                int tc = rem[i1];
                int rc = rem[i2];
                RunoutOrder ro;
                ro.card_a = static_cast<uint8_t>(tc);
                ro.card_b = static_cast<uint8_t>(rc);
                ro.sorted_local_ids.reserve(N);
                std::vector<std::pair<uint32_t, int>> tmp;
                tmp.reserve(N);
                for (int i = 0; i < N; ++i) {
                    if (combos[i].c1 == tc || combos[i].c2 == tc || combos[i].c1 == rc || combos[i].c2 == rc) continue;
                    int cards[7] = {combos[i].c1, combos[i].c2, board[0], board[1], board[2], tc, rc};
                    tmp.emplace_back(evaluate_cards(cards, 7), i);
                }
                std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) {
                    return a.first < b.first;
                });
                ro.sorted_evals.reserve(tmp.size());
                for (const auto& kv : tmp) {
                    ro.sorted_evals.push_back(kv.first);
                    ro.sorted_local_ids.push_back(kv.second);
                }
                turn_runouts.push_back(std::move(ro));
            }
            // For any valid deal (i, j) (4 distinct cards), prob a random 2-card runout avoids all 4 cards is (45*44)/(49*48)
            runout_denom_ = static_cast<double>(NUM_FLOP_RUNOUTS) * (45.0 * 44.0) / (49.0 * 48.0);
        }

        // Build game tree starting at root (actor = 0 = hero)
        pot0_ = pot;
        eff_stack_ = eff_stack;
        board_len_ = board_len;
        combos_ = &combos;
        turn_runouts_ = &turn_runouts;
        N_ = N;
        use_leaf_oracle_ = (board_len == 3 && leaf_cfv_p0 != nullptr && leaf_cfv_p1 != nullptr);
        leaf_oracle_is_1326_ = (use_leaf_oracle_ && leaf_cfv_len == 1326);
        combo_buckets_2d_.clear();
        if (use_leaf_oracle_) {
            if (leaf_oracle_is_1326_) {
                leaf_cfv_p0_1326_.assign(leaf_cfv_p0, leaf_cfv_p0 + 1326);
                leaf_cfv_p1_1326_.assign(leaf_cfv_p1, leaf_cfv_p1 + 1326);
            } else {
                BoardMeta bm = compute_board_meta(board, board_len);
                combo_buckets_2d_.resize(N);
                for (int i = 0; i < N; ++i) {
                    combo_buckets_2d_[i] = static_cast<uint8_t>(
                        postflop_bucket_2d_64(combos[i].c1, combos[i].c2, board, bm)
                    );
                }
                for (int b = 0; b < 64; ++b) {
                    leaf_cfv_p0_[b] = leaf_cfv_p0[b];
                    leaf_cfv_p1_[b] = leaf_cfv_p1[b];
                }
            }
        }
        nodes_.clear();
        nodes_.reserve(64);

        double eff_s = std::max(0.0, eff_stack);
        double tc = std::max(0.0, std::min(to_call, eff_s));
        int min_r = std::max(1, min_raise_add);

        // Root node: player 0 (Hero) to act.
        // If to_call == 0:
        //   if hero_is_oop == 1: Hero is first to act (check -> Villain acts; bet -> Villain faces bet).
        //   if hero_is_oop == 0: Villain already checked, Hero acts as IP (check -> Showdown; bet -> Villain faces bet).
        // If to_call > 0:
        //   Villain already bet `tc` (included in `pot`). Hero can fold, call `tc` (-> Showdown), or raise!
        int root_id = build_tree(
            /*actor=*/0,
            /*inv0=*/0.0,
            /*inv1=*/0.0,
            /*to_call=*/tc,
            /*stack0=*/eff_s,
            /*stack1=*/eff_s,
            /*raises=*/(tc > 0.0 ? 1 : 0),
            /*checked_once=*/(tc == 0.0 && hero_is_oop == 0),
            /*min_raise_add=*/min_r
        );

        // Allocate DCFR buffers
        for (auto& nd : nodes_) {
            if (!nd.is_terminal) {
                size_t sz = static_cast<size_t>(N) * nd.children.size();
                nd.regret_sum.assign(sz, 0.0f);
                nd.strategy_sum.assign(sz, 0.0f);
            }
        }

        // Run Discounted CFR (DCFR: alpha=1.5, beta=0.0, gamma=2.0)
        int iters_done = 0;
        double last_expl = 999.0;
        std::vector<double> ev_buf(N, 0.0);

        // Adapt max_iters slightly for Flop/Turn multi-runout to keep latency snappy
        int eff_max_iters = max_iters;
        if (board_len == 4 && eff_max_iters > 120) eff_max_iters = 120;
        if (board_len == 3 && eff_max_iters > 90) eff_max_iters = 90;

        for (int it = 1; it <= eff_max_iters; ++it) {
            iters_done = it;
            double t = static_cast<double>(it);
            double pos_disc = std::pow(t, 1.5) / (std::pow(t, 1.5) + 1.0);
            double strat_w = std::pow(t / (t + 1.0), 2.0);

            // Alternating DCFR updates (player 0, then player 1)
            cfr_traverse(root_id, 0, prior0, prior1, pos_disc, strat_w, ev_buf);
            cfr_traverse(root_id, 1, prior0, prior1, pos_disc, strat_w, ev_buf);

            if (it == eff_max_iters || (it >= 40 && it % 25 == 0)) {
                last_expl = compute_exploitability_pct(root_id, prior0, prior1, z_total);
                if (last_expl <= target_exploitability_pct) break;
            }
        }

        // Extract Hero's exact average strategy and exact action EVs at root
        const SGNode& root = nodes_[root_id];
        int n_act = static_cast<int>(root.children.size());
        std::vector<double> hero_strat(n_act, 0.0);
        get_avg_strategy(root, hero_local, hero_strat.data());

        // Compute exact action EVs against opponent's average strategy
        std::vector<double> act_evs(n_act, 0.0);
        for (int a = 0; a < n_act; ++a) {
            std::vector<double> child_ev(N, 0.0);
            eval_avg_strategy(root.children[a], 0, prior1, child_ev);
            act_evs[a] = child_ev[hero_local] / hero_opp_mass;
        }

        double p_fold = 0.0, p_call = 0.0, p_raise = 0.0;
        double ev_fold = 0.0, ev_call = 0.0;
        double best_raise_ev = -1e18;
        int best_raise_added = 0;
        double weighted_raise_ev_num = 0.0;
        double weighted_raise_prob = 0.0;

        res.num_actions = std::min(n_act, 8);
        for (int a = 0; a < n_act; ++a) {
            int at = root.act_types[a];
            int added = root.act_added[a];
            double p = hero_strat[a];
            double ev = act_evs[a];
            if (a < 8) {
                res.action_types[a] = at;
                res.action_amounts[a] = added;
                res.action_probs[a] = p;
                res.action_evs[a] = ev;
            }
            if (at == 0) {
                p_fold += p;
                ev_fold = ev;
            } else if (at == 1) {
                p_call += p;
                ev_call = ev;
            } else {
                p_raise += p;
                weighted_raise_ev_num += p * ev;
                weighted_raise_prob += p;
                if (ev > best_raise_ev) {
                    best_raise_ev = ev;
                    best_raise_added = added;
                }
            }
        }

        // Choose recommended raise size: highest probability raise size if p_raise > 0.05 else highest EV raise size
        double best_raise_p = -1.0;
        int mode_raise_added = best_raise_added;
        for (int a = 0; a < n_act; ++a) {
            if (root.act_types[a] >= 2 && hero_strat[a] > best_raise_p) {
                best_raise_p = hero_strat[a];
                mode_raise_added = root.act_added[a];
            }
        }

        res.prob_fold = p_fold;
        res.prob_call = p_call;
        res.prob_raise = p_raise;
        res.ev_fold = ev_fold;
        res.ev_call = ev_call;
        res.ev_raise = (weighted_raise_prob > 0.02)
            ? (weighted_raise_ev_num / weighted_raise_prob)
            : (best_raise_ev > -1e17 ? best_raise_ev : ev_call);
        res.best_raise_to = hero_street_bet + (p_raise >= 0.05 ? mode_raise_added : best_raise_added);
        res.exploitability_pct = last_expl;
        res.iterations = iters_done;
        res.active_combos = N;
        auto t1 = std::chrono::steady_clock::now();
        res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        res.valid = 1;
        return res;
    }

    // Solve a Turn subgame (board_len == 4) and return exact 64-bucket DCFR Counterfactual Values for P0
    // Used by the 14-core OpenMP dataset generator to train the RTX 4060 PyTorch CFV Value Network!
    bool solve_turn_cfv_64(
        const int* board,
        double pot,
        double eff_stack,
        const float* range_p0,
        const float* range_p1,
        int max_iters,
        float* out_cfv_64,
        float* out_mask_64
    ) {
        for (int b = 0; b < 64; ++b) {
            out_cfv_64[b] = 0.5f;
            out_mask_64[b] = 0.0f;
        }
        if (pot <= 0.0) pot = 10.0;
        bool on_board[52] = {false};
        for (int i = 0; i < 4; ++i) on_board[board[i]] = true;

        std::vector<Combo> combos;
        combos.reserve(400);
        std::vector<double> prior0, prior1;
        prior0.reserve(400);
        prior1.reserve(400);

        int idx = 0;
        for (int c1 = 0; c1 < 51; ++c1) {
            for (int c2 = c1 + 1; c2 < 52; ++c2, ++idx) {
                if (on_board[c1] || on_board[c2]) continue;
                float w0 = std::max(0.0f, range_p0[idx]);
                float w1 = std::max(0.0f, range_p1[idx]);
                if (w0 < 1e-4f && w1 < 1e-4f) continue;
                Combo cb{};
                cb.c1 = static_cast<uint8_t>(c1);
                cb.c2 = static_cast<uint8_t>(c2);
                cb.full_idx = static_cast<uint16_t>(idx);
                combos.push_back(cb);
                prior0.push_back(static_cast<double>(w0));
                prior1.push_back(static_cast<double>(w1));
            }
        }
        int N = static_cast<int>(combos.size());
        if (N < 8) return false;

        double s0 = 0.0, s1 = 0.0;
        for (int i = 0; i < N; ++i) { s0 += prior0[i]; s1 += prior1[i]; }
        if (s0 <= 1e-9 || s1 <= 1e-9) return false;
        for (int i = 0; i < N; ++i) { prior0[i] /= s0; prior1[i] /= s1; }

        // Precompute exact 48 river runouts
        std::vector<RunoutOrder> turn_runouts;
        turn_runouts.reserve(48);
        for (int rc = 0; rc < 52; ++rc) {
            if (on_board[rc]) continue;
            RunoutOrder ro;
            ro.card_a = static_cast<uint8_t>(rc);
            ro.card_b = 255;
            std::vector<std::pair<uint32_t, int>> tmp;
            tmp.reserve(N);
            for (int i = 0; i < N; ++i) {
                if (combos[i].c1 == rc || combos[i].c2 == rc) continue;
                int cards[7] = {combos[i].c1, combos[i].c2, board[0], board[1], board[2], board[3], rc};
                tmp.emplace_back(evaluate_cards(cards, 7), i);
            }
            std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            ro.sorted_evals.reserve(tmp.size());
            ro.sorted_local_ids.reserve(tmp.size());
            for (const auto& kv : tmp) {
                ro.sorted_evals.push_back(kv.first);
                ro.sorted_local_ids.push_back(kv.second);
            }
            turn_runouts.push_back(std::move(ro));
        }

        pot0_ = pot;
        eff_stack_ = eff_stack;
        runout_denom_ = 44.0;
        board_len_ = 4;
        N_ = N;
        combos_ = &combos;
        turn_runouts_ = &turn_runouts;
        use_leaf_oracle_ = false;
        nodes_.clear();

        int min_r = std::max(10, static_cast<int>(pot * 0.33));
        int root_id = build_tree(0, 0.0, 0.0, 0.0, eff_stack, eff_stack, 0, false, min_r);

        for (auto& nd : nodes_) {
            if (!nd.is_terminal) {
                size_t sz = static_cast<size_t>(N) * nd.children.size();
                nd.regret_sum.assign(sz, 0.0f);
                nd.strategy_sum.assign(sz, 0.0f);
            }
        }

        std::vector<double> ev_buf(N, 0.0);
        for (int t = 1; t <= max_iters; ++t) {
            double tf = static_cast<double>(t);
            double t15 = std::pow(tf, 1.5);
            double pos_disc = t15 / (t15 + 1.0);
            double strat_w = std::pow(tf / (tf + 1.0), 2.0);
            cfr_traverse(root_id, 0, prior0, prior1, pos_disc, strat_w, ev_buf);
            cfr_traverse(root_id, 1, prior0, prior1, pos_disc, strat_w, ev_buf);
        }

        // Exact Nash EV for every combo of Player 0
        std::vector<double> ev0(N, 0.0);
        eval_avg_strategy(root_id, 0, prior1, ev0);

        double card_p1[52] = {0.0};
        for (int j = 0; j < N; ++j) {
            card_p1[combos[j].c1] += prior1[j];
            card_p1[combos[j].c2] += prior1[j];
        }

        BoardMeta bm = compute_board_meta(board, 4);
        double b_num[64] = {0.0};
        double b_den[64] = {0.0};
        for (int i = 0; i < N; ++i) {
            if (prior0[i] <= 1e-6) continue;
            double valid_opp = 1.0 - card_p1[combos[i].c1] - card_p1[combos[i].c2] + prior1[i];
            if (valid_opp <= 1e-6) continue;
            double ev_share = ev0[i] / (valid_opp * pot0_);
            ev_share = std::max(-0.5, std::min(1.5, ev_share));
            int b = postflop_bucket_2d_64(combos[i].c1, combos[i].c2, board, bm);
            b_num[b] += prior0[i] * ev_share;
            b_den[b] += prior0[i];
        }

        for (int b = 0; b < 64; ++b) {
            if (b_den[b] > 1e-6) {
                out_cfv_64[b] = static_cast<float>(b_num[b] / b_den[b]);
                out_mask_64[b] = 1.0f;
            }
        }
        return true;
    }

    // ReBeL-1326: Solve a Turn subgame (board_len == 4) and return exact 1,326-combo Nash CFVs (ZERO bucket loss!)
    bool solve_turn_cfv_1326(
        const int* board,
        double pot,
        double eff_stack,
        const float* range_p0,
        const float* range_p1,
        int max_iters,
        float* out_cfv_1326,
        float* out_mask_1326
    ) {
        for (int i = 0; i < 1326; ++i) {
            out_cfv_1326[i] = 0.5f;
            out_mask_1326[i] = 0.0f;
        }
        if (pot <= 0.0) pot = 10.0;
        bool on_board[52] = {false};
        for (int i = 0; i < 4; ++i) on_board[board[i]] = true;

        std::vector<Combo> combos;
        combos.reserve(400);
        std::vector<double> prior0, prior1;
        prior0.reserve(400);
        prior1.reserve(400);

        int idx = 0;
        for (int c1 = 0; c1 < 51; ++c1) {
            for (int c2 = c1 + 1; c2 < 52; ++c2, ++idx) {
                if (on_board[c1] || on_board[c2]) continue;
                float w0 = std::max(0.0f, range_p0[idx]);
                float w1 = std::max(0.0f, range_p1[idx]);
                if (w0 < 1e-4f && w1 < 1e-4f) continue;
                Combo cb{};
                cb.c1 = static_cast<uint8_t>(c1);
                cb.c2 = static_cast<uint8_t>(c2);
                cb.full_idx = static_cast<uint16_t>(idx);
                combos.push_back(cb);
                prior0.push_back(static_cast<double>(w0));
                prior1.push_back(static_cast<double>(w1));
            }
        }
        int N = static_cast<int>(combos.size());
        if (N < 8) return false;

        double s0 = 0.0, s1 = 0.0;
        for (int i = 0; i < N; ++i) { s0 += prior0[i]; s1 += prior1[i]; }
        if (s0 <= 1e-9 || s1 <= 1e-9) return false;
        for (int i = 0; i < N; ++i) { prior0[i] /= s0; prior1[i] /= s1; }

        std::vector<RunoutOrder> turn_runouts;
        turn_runouts.reserve(48);
        for (int rc = 0; rc < 52; ++rc) {
            if (on_board[rc]) continue;
            RunoutOrder ro;
            ro.card_a = static_cast<uint8_t>(rc);
            ro.card_b = 255;
            std::vector<std::pair<uint32_t, int>> tmp;
            tmp.reserve(N);
            for (int i = 0; i < N; ++i) {
                if (combos[i].c1 == rc || combos[i].c2 == rc) continue;
                int cards[7] = {combos[i].c1, combos[i].c2, board[0], board[1], board[2], board[3], rc};
                tmp.emplace_back(evaluate_cards(cards, 7), i);
            }
            std::sort(tmp.begin(), tmp.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            ro.sorted_evals.reserve(tmp.size());
            ro.sorted_local_ids.reserve(tmp.size());
            for (const auto& kv : tmp) {
                ro.sorted_evals.push_back(kv.first);
                ro.sorted_local_ids.push_back(kv.second);
            }
            turn_runouts.push_back(std::move(ro));
        }

        pot0_ = pot;
        eff_stack_ = eff_stack;
        runout_denom_ = 44.0;
        board_len_ = 4;
        N_ = N;
        combos_ = &combos;
        turn_runouts_ = &turn_runouts;
        use_leaf_oracle_ = false;
        leaf_oracle_is_1326_ = false;
        nodes_.clear();

        int min_r = std::max(10, static_cast<int>(pot * 0.33));
        int root_id = build_tree(0, 0.0, 0.0, 0.0, eff_stack, eff_stack, 0, false, min_r);
        for (auto& nd : nodes_) {
            if (!nd.is_terminal) {
                size_t sz = static_cast<size_t>(N) * nd.children.size();
                nd.regret_sum.assign(sz, 0.0f);
                nd.strategy_sum.assign(sz, 0.0f);
            }
        }

        std::vector<double> ev_buf(N, 0.0);
        for (int t = 1; t <= max_iters; ++t) {
            double tf = static_cast<double>(t);
            double t15 = std::pow(tf, 1.5);
            double pos_disc = t15 / (t15 + 1.0);
            double strat_w = std::pow(tf / (tf + 1.0), 2.0);
            cfr_traverse(root_id, 0, prior0, prior1, pos_disc, strat_w, ev_buf);
            cfr_traverse(root_id, 1, prior0, prior1, pos_disc, strat_w, ev_buf);
        }

        std::vector<double> ev0(N, 0.0);
        eval_avg_strategy(root_id, 0, prior1, ev0);

        double card_p1[52] = {0.0};
        for (int j = 0; j < N; ++j) {
            card_p1[combos[j].c1] += prior1[j];
            card_p1[combos[j].c2] += prior1[j];
        }

        for (int i = 0; i < N; ++i) {
            if (prior0[i] <= 1e-6) continue;
            double valid_opp = 1.0 - card_p1[combos[i].c1] - card_p1[combos[i].c2] + prior1[i];
            if (valid_opp <= 1e-6) continue;
            double ev_share = ev0[i] / (valid_opp * pot0_);
            ev_share = std::max(-0.5, std::min(1.5, ev_share));
            int fidx = combos[i].full_idx;
            out_cfv_1326[fidx] = static_cast<float>(ev_share);
            out_mask_1326[fidx] = 1.0f;
        }
        return true;
    }

private:
    double pot0_ = 1.0;
    double eff_stack_ = 1000.0;
    double runout_denom_ = 44.0;
    int board_len_ = 5;
    int N_ = 0;
    bool use_leaf_oracle_ = false;
    bool leaf_oracle_is_1326_ = false;
    float leaf_cfv_p0_[64] = {0.5f};
    float leaf_cfv_p1_[64] = {0.5f};
    std::vector<float> leaf_cfv_p0_1326_;
    std::vector<float> leaf_cfv_p1_1326_;
    std::vector<uint8_t> combo_buckets_2d_;
    const std::vector<Combo>* combos_ = nullptr;
    const std::vector<RunoutOrder>* turn_runouts_ = nullptr;
    std::vector<SGNode> nodes_;

    int add_terminal(bool is_fold, int fold_winner, double inv0, double inv1) {
        int id = static_cast<int>(nodes_.size());
        SGNode nd;
        nd.is_terminal = true;
        nd.is_fold = is_fold;
        nd.fold_winner = fold_winner;
        nd.inv0 = inv0;
        nd.inv1 = inv1;
        nodes_.push_back(std::move(nd));
        return id;
    }

    int build_tree(
        int actor,
        double inv0,
        double inv1,
        double to_call,
        double stack0,
        double stack1,
        int raises,
        bool checked_once,
        int min_raise_add
    ) {
        int id = static_cast<int>(nodes_.size());
        SGNode nd;
        nd.is_terminal = false;
        nd.actor = actor;
        nd.inv0 = inv0;
        nd.inv1 = inv1;
        nodes_.push_back(std::move(nd));

        double my_stack = (actor == 0) ? stack0 : stack1;
        double opp_stack = (actor == 0) ? stack1 : stack0;
        double cur_pot = pot0_ + inv0 + inv1;
        int other = 1 - actor;

        std::vector<int> act_types;
        std::vector<int> act_added;
        std::vector<int> children;

        auto push_act = [&](int atype, int added, int child_id) {
            act_types.push_back(atype);
            act_added.push_back(added);
            children.push_back(child_id);
        };

        if (to_call > 0.0) {
            // 1. Fold
            int fold_id = add_terminal(true, other, inv0, inv1);
            push_act(0, 0, fold_id);

            // 2. Call -> Showdown
            double call_amt = std::min(to_call, my_stack);
            double n_inv0 = inv0 + (actor == 0 ? call_amt : 0.0);
            double n_inv1 = inv1 + (actor == 1 ? call_amt : 0.0);
            int call_id = add_terminal(false, -1, n_inv0, n_inv1);
            push_act(1, static_cast<int>(std::llround(call_amt)), call_id);

            // 3. Raise / 3-Bet / All-In (allow full Bet -> Raise -> 3-Bet/All-In!)
            double max_add = std::min(my_stack, to_call + opp_stack);
            double min_add = std::max(to_call + static_cast<double>(min_raise_add), to_call * 2.0);
            if (raises < 3 && max_add > to_call + 0.5) {
                double pot_after_call = cur_pot + to_call;
                std::vector<double> targets;
                if (raises == 1) {
                    targets.push_back(to_call + pot_after_call * 0.65);
                }
                targets.push_back(max_add); // all-in (on 3-bet / jam)

                std::vector<int> uniq_adds;
                for (double tgt : targets) {
                    double clamped = std::max(min_add, std::min(max_add, tgt));
                    if (clamped >= max_add * 0.85) clamped = max_add;
                    int add_i = static_cast<int>(std::llround(clamped));
                    if (add_i <= static_cast<int>(std::llround(to_call))) continue;
                    bool dup = false;
                    for (int u : uniq_adds) {
                        if (std::abs(u - add_i) <= std::max(1, static_cast<int>(pot0_ * 0.08))) dup = true;
                    }
                    if (!dup) uniq_adds.push_back(add_i);
                }
                for (int add_i : uniq_adds) {
                    bool is_ai = (add_i >= static_cast<int>(std::llround(max_add)) - 1);
                    double raise_diff = static_cast<double>(add_i) - to_call;
                    int cid = build_tree(
                        other,
                        inv0 + (actor == 0 ? add_i : 0.0),
                        inv1 + (actor == 1 ? add_i : 0.0),
                        raise_diff,
                        stack0 - (actor == 0 ? add_i : 0.0),
                        stack1 - (actor == 1 ? add_i : 0.0),
                        raises + 1,
                        false,
                        std::max(min_raise_add, static_cast<int>(std::llround(raise_diff)))
                    );
                    push_act(is_ai ? 3 : 2, add_i, cid);
                }
            }
        } else {
            // Facing no bet: Check or Bet
            int check_id = -1;
            if (checked_once) {
                check_id = add_terminal(false, -1, inv0, inv1);
            } else {
                check_id = build_tree(other, inv0, inv1, 0.0, stack0, stack1, raises, true, min_raise_add);
            }
            push_act(1, 0, check_id);

            double max_add = std::min(my_stack, opp_stack);
            if (max_add >= static_cast<double>(min_raise_add)) {
                // PioSOLVER-style bet sizes: 33% pot, 75% pot, 150% overbet (on river), All-In
                std::vector<double> fracs = (board_len_ == 5)
                    ? std::vector<double>{0.35, 0.75, 1.40}
                    : std::vector<double>{0.35, 0.75};
                std::vector<int> uniq_adds;
                for (double f : fracs) {
                    double tgt = std::max(static_cast<double>(min_raise_add), cur_pot * f);
                    if (tgt >= max_add * 0.85) continue;
                    int add_i = static_cast<int>(std::llround(tgt));
                    bool dup = false;
                    for (int u : uniq_adds) {
                        if (std::abs(u - add_i) <= std::max(1, static_cast<int>(cur_pot * 0.12))) dup = true;
                    }
                    if (!dup) uniq_adds.push_back(add_i);
                }
                // Always include All-In when SPR <= 2.5 or as top sizing
                if (max_add <= cur_pot * 2.5 || uniq_adds.empty()) {
                    uniq_adds.push_back(static_cast<int>(std::llround(max_add)));
                }
                for (int add_i : uniq_adds) {
                    bool is_ai = (add_i >= static_cast<int>(std::llround(max_add)) - 1);
                    int cid = build_tree(
                        other,
                        inv0 + (actor == 0 ? add_i : 0.0),
                        inv1 + (actor == 1 ? add_i : 0.0),
                        static_cast<double>(add_i),
                        stack0 - (actor == 0 ? add_i : 0.0),
                        stack1 - (actor == 1 ? add_i : 0.0),
                        raises + 1,
                        false,
                        std::max(min_raise_add, add_i)
                    );
                    push_act(is_ai ? 3 : 2, add_i, cid);
                }
            }
        }

        nodes_[id].act_types = std::move(act_types);
        nodes_[id].act_added = std::move(act_added);
        nodes_[id].children = std::move(children);
        return id;
    }

    inline void get_current_strategy(const SGNode& nd, int combo_i, double* out) const {
        int n_act = static_cast<int>(nd.children.size());
        const float* reg = nd.regret_sum.data() + static_cast<size_t>(combo_i) * n_act;
        double pos_sum = 0.0;
        for (int a = 0; a < n_act; ++a) {
            if (reg[a] > 0.0f) pos_sum += static_cast<double>(reg[a]);
        }
        if (pos_sum > 0.0) {
            double inv = 1.0 / pos_sum;
            for (int a = 0; a < n_act; ++a) {
                out[a] = (reg[a] > 0.0f) ? (static_cast<double>(reg[a]) * inv) : 0.0;
            }
        } else {
            double u = 1.0 / n_act;
            for (int a = 0; a < n_act; ++a) out[a] = u;
        }
    }

    inline void get_avg_strategy(const SGNode& nd, int combo_i, double* out) const {
        int n_act = static_cast<int>(nd.children.size());
        const float* ssum = nd.strategy_sum.data() + static_cast<size_t>(combo_i) * n_act;
        double s = 0.0;
        for (int a = 0; a < n_act; ++a) s += static_cast<double>(ssum[a]);
        if (s > 1e-12) {
            double inv = 1.0 / s;
            for (int a = 0; a < n_act; ++a) out[a] = static_cast<double>(ssum[a]) * inv;
        } else {
            double u = 1.0 / n_act;
            for (int a = 0; a < n_act; ++a) out[a] = u;
        }
    }

    // Exact O(N) blocker-aware terminal evaluation (constant-sum = pot0_)
    void eval_terminal(
        const SGNode& nd,
        int traverser,
        const std::vector<double>& opp_reach,
        std::vector<double>& out_ev
    ) const {
        const auto& combos = *combos_;
        double my_inv = (traverser == 0) ? nd.inv0 : nd.inv1;
        double opp_inv = (traverser == 0) ? nd.inv1 : nd.inv0;

        if (nd.is_fold) {
            double pay = (nd.fold_winner == traverser) ? (pot0_ + opp_inv) : (-my_inv);
            double total_opp = 0.0;
            double card_opp[52] = {0.0};
            for (int j = 0; j < N_; ++j) {
                double r = opp_reach[j];
                total_opp += r;
                card_opp[combos[j].c1] += r;
                card_opp[combos[j].c2] += r;
            }
            for (int i = 0; i < N_; ++i) {
                double valid_opp = total_opp - card_opp[combos[i].c1] - card_opp[combos[i].c2] + opp_reach[i];
                out_ev[i] = pay * valid_opp;
            }
            return;
        }

        // Showdown
        double pay_win = pot0_ + opp_inv;
        double pay_tie = 0.5 * (pot0_ + opp_inv - my_inv);
        double pay_loss = -my_inv;

        if (board_len_ == 5) {
            double total_opp = 0.0;
            double card_opp[52] = {0.0};
            for (int j = 0; j < N_; ++j) {
                double r = opp_reach[j];
                total_opp += r;
                card_opp[combos[j].c1] += r;
                card_opp[combos[j].c2] += r;
            }
            double win_total = 0.0;
            double win_card[52] = {0.0};
            int i = 0;
            while (i < N_) {
                int j = i + 1;
                uint32_t ev_val = combos[i].river_eval;
                while (j < N_ && combos[j].river_eval == ev_val) ++j;

                double grp_total = 0.0;
                double grp_card[52] = {0.0};
                for (int k = i; k < j; ++k) {
                    double r = opp_reach[k];
                    grp_total += r;
                    grp_card[combos[k].c1] += r;
                    grp_card[combos[k].c2] += r;
                }
                for (int k = i; k < j; ++k) {
                    int c1 = combos[k].c1, c2 = combos[k].c2;
                    double valid_all = total_opp - card_opp[c1] - card_opp[c2] + opp_reach[k];
                    double wins = win_total - win_card[c1] - win_card[c2];
                    double ties = grp_total - grp_card[c1] - grp_card[c2] + opp_reach[k];
                    double losses = valid_all - wins - ties;
                    out_ev[k] = pay_win * wins + pay_tie * ties + pay_loss * losses;
                }
                for (int k = i; k < j; ++k) {
                    double r = opp_reach[k];
                    win_total += r;
                    win_card[combos[k].c1] += r;
                    win_card[combos[k].c2] += r;
                }
                i = j;
            }
            return;
        }

        // Flop (3-card) or Turn (4-card): blocker-aware average over precomputed runouts
        std::fill(out_ev.begin(), out_ev.end(), 0.0);
        const double inv_denom = 1.0 / std::max(1.0, runout_denom_);
        for (const auto& ro : *turn_runouts_) {
            const auto& ids = ro.sorted_local_ids;
            const auto& evals = ro.sorted_evals;
            int M = static_cast<int>(ids.size());

            double total_opp = 0.0;
            double card_opp[52] = {0.0};
            for (int p = 0; p < M; ++p) {
                int idx = ids[p];
                double r = opp_reach[idx];
                total_opp += r;
                card_opp[combos[idx].c1] += r;
                card_opp[combos[idx].c2] += r;
            }

            double win_total = 0.0;
            double win_card[52] = {0.0};
            int p = 0;
            while (p < M) {
                int q = p + 1;
                uint32_t ev_val = evals[p];
                while (q < M && evals[q] == ev_val) ++q;

                double grp_total = 0.0;
                double grp_card[52] = {0.0};
                for (int k = p; k < q; ++k) {
                    int idx = ids[k];
                    double r = opp_reach[idx];
                    grp_total += r;
                    grp_card[combos[idx].c1] += r;
                    grp_card[combos[idx].c2] += r;
                }
                for (int k = p; k < q; ++k) {
                    int idx = ids[k];
                    int c1 = combos[idx].c1, c2 = combos[idx].c2;
                    double valid_all = total_opp - card_opp[c1] - card_opp[c2] + opp_reach[idx];
                    double wins = win_total - win_card[c1] - win_card[c2];
                    double ties = grp_total - grp_card[c1] - grp_card[c2] + opp_reach[idx];
                    double losses = valid_all - wins - ties;
                    out_ev[idx] += (pay_win * wins + pay_tie * ties + pay_loss * losses) * inv_denom;
                }
                for (int k = p; k < q; ++k) {
                    int idx = ids[k];
                    double r = opp_reach[idx];
                    win_total += r;
                    win_card[combos[idx].c1] += r;
                    win_card[combos[idx].c2] += r;
                }
                p = q;
            }
        }

        // Depth-Limited Flop Leaf Oracle (DeepStack / ReBeL style!):
        // On non-all-in Flop showdown leaves, blend RTX 4060 Neural Turn-Continuation CFV (65%)
        // with exact runout equity (35%) so Turn/River betting implied odds & position are modeled!
        if (use_leaf_oracle_ && board_len_ == 3 && nd.inv0 < eff_stack_ - 1e-3 && nd.inv1 < eff_stack_ - 1e-3) {
            double total_opp = 0.0;
            double card_opp[52] = {0.0};
            for (int j = 0; j < N_; ++j) {
                double r = opp_reach[j];
                total_opp += r;
                card_opp[combos[j].c1] += r;
                card_opp[combos[j].c2] += r;
            }
            const float* cfv_arr = leaf_oracle_is_1326_
                ? ((traverser == 0) ? leaf_cfv_p0_1326_.data() : leaf_cfv_p1_1326_.data())
                : ((traverser == 0) ? leaf_cfv_p0_ : leaf_cfv_p1_);
            double total_pot = pot0_ + nd.inv0 + nd.inv1;
            for (int i = 0; i < N_; ++i) {
                double valid_opp = total_opp - card_opp[combos[i].c1] - card_opp[combos[i].c2] + opp_reach[i];
                if (valid_opp < 0.0) valid_opp = 0.0;
                double share = leaf_oracle_is_1326_
                    ? static_cast<double>(cfv_arr[combos[i].full_idx])
                    : static_cast<double>(cfv_arr[combo_buckets_2d_[i]]);
                double neural_ev = (total_pot * share - my_inv) * valid_opp;
                out_ev[i] = 0.65 * neural_ev + 0.35 * out_ev[i];
            }
        }
    }

    void cfr_traverse(
        int node_id,
        int traverser,
        const std::vector<double>& reach0,
        const std::vector<double>& reach1,
        double pos_disc,
        double strat_w,
        std::vector<double>& out_ev
    ) {
        SGNode& nd = nodes_[node_id];
        if (nd.is_terminal) {
            eval_terminal(nd, traverser, (traverser == 0 ? reach1 : reach0), out_ev);
            return;
        }

        int n_act = static_cast<int>(nd.children.size());
        std::vector<double> strat(static_cast<size_t>(N_) * n_act);
        for (int i = 0; i < N_; ++i) {
            get_current_strategy(nd, i, strat.data() + static_cast<size_t>(i) * n_act);
        }

        if (nd.actor == traverser) {
            std::vector<std::vector<double>> act_evs(n_act, std::vector<double>(N_, 0.0));
            const auto& my_reach = (traverser == 0) ? reach0 : reach1;

            for (int a = 0; a < n_act; ++a) {
                std::vector<double> next_r(N_);
                for (int i = 0; i < N_; ++i) {
                    next_r[i] = my_reach[i] * strat[static_cast<size_t>(i) * n_act + a];
                }
                if (traverser == 0) {
                    cfr_traverse(nd.children[a], traverser, next_r, reach1, pos_disc, strat_w, act_evs[a]);
                } else {
                    cfr_traverse(nd.children[a], traverser, reach0, next_r, pos_disc, strat_w, act_evs[a]);
                }
            }

            for (int i = 0; i < N_; ++i) {
                double node_u = 0.0;
                const double* st_i = strat.data() + static_cast<size_t>(i) * n_act;
                for (int a = 0; a < n_act; ++a) node_u += st_i[a] * act_evs[a][i];
                out_ev[i] = node_u;

                float* reg_i = nd.regret_sum.data() + static_cast<size_t>(i) * n_act;
                float* ssum_i = nd.strategy_sum.data() + static_cast<size_t>(i) * n_act;
                double mr = my_reach[i];
                for (int a = 0; a < n_act; ++a) {
                    double r_old = static_cast<double>(reg_i[a]);
                    // DCFR discounting (alpha=1.5, beta=0 -> negative regrets clipped to 0)
                    r_old = (r_old > 0.0) ? (r_old * pos_disc) : 0.0;
                    double r_new = r_old + (act_evs[a][i] - node_u);
                    reg_i[a] = static_cast<float>(r_new > 0.0 ? r_new : 0.0);
                    ssum_i[a] = static_cast<float>(static_cast<double>(ssum_i[a]) * strat_w + mr * st_i[a]);
                }
            }
        } else {
            // Opponent node: propagate opponent reach weighted by current strategy
            std::fill(out_ev.begin(), out_ev.end(), 0.0);
            const auto& opp_reach = (nd.actor == 0) ? reach0 : reach1;
            std::vector<double> child_ev(N_, 0.0);

            for (int a = 0; a < n_act; ++a) {
                std::vector<double> next_opp(N_);
                for (int i = 0; i < N_; ++i) {
                    next_opp[i] = opp_reach[i] * strat[static_cast<size_t>(i) * n_act + a];
                }
                if (nd.actor == 0) {
                    cfr_traverse(nd.children[a], traverser, next_opp, reach1, pos_disc, strat_w, child_ev);
                } else {
                    cfr_traverse(nd.children[a], traverser, reach0, next_opp, pos_disc, strat_w, child_ev);
                }
                for (int i = 0; i < N_; ++i) out_ev[i] += child_ev[i];
            }
        }
    }

    // Best-Response traversal against opponent's average strategy
    void best_response_traverse(
        int node_id,
        int br_player,
        const std::vector<double>& opp_reach,
        std::vector<double>& out_ev
    ) const {
        const SGNode& nd = nodes_[node_id];
        if (nd.is_terminal) {
            eval_terminal(nd, br_player, opp_reach, out_ev);
            return;
        }
        int n_act = static_cast<int>(nd.children.size());
        if (nd.actor == br_player) {
            std::vector<double> child_ev(N_, 0.0);
            for (int a = 0; a < n_act; ++a) {
                best_response_traverse(nd.children[a], br_player, opp_reach, child_ev);
                if (a == 0) {
                    out_ev = child_ev;
                } else {
                    for (int i = 0; i < N_; ++i) {
                        if (child_ev[i] > out_ev[i]) out_ev[i] = child_ev[i];
                    }
                }
            }
        } else {
            std::fill(out_ev.begin(), out_ev.end(), 0.0);
            std::vector<double> child_ev(N_, 0.0);
            std::vector<double> next_opp(N_, 0.0);
            std::vector<double> avg_s(n_act, 0.0);
            for (int a = 0; a < n_act; ++a) {
                for (int i = 0; i < N_; ++i) {
                    get_avg_strategy(nd, i, avg_s.data());
                    next_opp[i] = opp_reach[i] * avg_s[a];
                }
                best_response_traverse(nd.children[a], br_player, next_opp, child_ev);
                for (int i = 0; i < N_; ++i) out_ev[i] += child_ev[i];
            }
        }
    }

    // Evaluate a player's EV assuming both players follow average strategy (used for root action EVs)
    void eval_avg_strategy(
        int node_id,
        int hero_player,
        const std::vector<double>& opp_reach,
        std::vector<double>& out_ev
    ) const {
        const SGNode& nd = nodes_[node_id];
        if (nd.is_terminal) {
            eval_terminal(nd, hero_player, opp_reach, out_ev);
            return;
        }
        int n_act = static_cast<int>(nd.children.size());
        std::fill(out_ev.begin(), out_ev.end(), 0.0);
        std::vector<double> child_ev(N_, 0.0);
        std::vector<double> avg_s(n_act, 0.0);

        if (nd.actor == hero_player) {
            for (int a = 0; a < n_act; ++a) {
                eval_avg_strategy(nd.children[a], hero_player, opp_reach, child_ev);
                for (int i = 0; i < N_; ++i) {
                    get_avg_strategy(nd, i, avg_s.data());
                    out_ev[i] += avg_s[a] * child_ev[i];
                }
            }
        } else {
            std::vector<double> next_opp(N_, 0.0);
            for (int a = 0; a < n_act; ++a) {
                for (int i = 0; i < N_; ++i) {
                    get_avg_strategy(nd, i, avg_s.data());
                    next_opp[i] = opp_reach[i] * avg_s[a];
                }
                eval_avg_strategy(nd.children[a], hero_player, next_opp, child_ev);
                for (int i = 0; i < N_; ++i) out_ev[i] += child_ev[i];
            }
        }
    }

    double compute_exploitability_pct(
        int root_id,
        const std::vector<double>& prior0,
        const std::vector<double>& prior1,
        double z_total
    ) const {
        std::vector<double> br0(N_, 0.0), br1(N_, 0.0);
        best_response_traverse(root_id, 0, prior1, br0);
        best_response_traverse(root_id, 1, prior0, br1);
        double e0 = 0.0, e1 = 0.0;
        for (int i = 0; i < N_; ++i) {
            e0 += prior0[i] * br0[i];
            e1 += prior1[i] * br1[i];
        }
        e0 /= z_total;
        e1 /= z_total;
        double expl_chips = std::max(0.0, 0.5 * (e0 + e1 - pot0_));
        return (expl_chips / pot0_) * 100.0;
    }
};

} // namespace poker_cpp
