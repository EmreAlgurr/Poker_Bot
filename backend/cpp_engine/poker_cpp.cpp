#include "eval.hpp"
#include "mccfr_engine.hpp"
#include "mccfr_v4.hpp"
#include "mccfr_6max_v5.hpp"
#include "mccfr_6max_v6.hpp"
#include "subgame_solver.hpp"

#include <cstdint>
#include <cstring>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

EXPORT int cpp_version() {
    return 6;
}

EXPORT uint32_t cpp_evaluate_cards(const int* cards, int n) {
    return poker_cpp::evaluate_cards(cards, n);
}

EXPORT int cpp_preflop_bucket(int c1, int c2) {
    return poker_cpp::preflop_bucket(c1, c2);
}

EXPORT void cpp_fast_postflop_bucket(
    int c1,
    int c2,
    const int* board,
    int board_len,
    int* out_bucket,
    int* out_tex
) {
    auto meta = poker_cpp::compute_board_meta(board, board_len);
    *out_bucket = poker_cpp::fast_postflop_bucket_with_meta(c1, c2, board, meta);
    *out_tex = meta.tex_bucket;
}

// Fast C++ Monte Carlo equity vs weighted 1,326-combo opponent range (or uniform if range_weights == nullptr)
EXPORT double cpp_estimate_equity(
    int h0,
    int h1,
    const int* board,
    int board_len,
    int num_opponents,
    const float* range_weights,
    int iterations,
    uint64_t seed
) {
    if (iterations <= 0) iterations = 400;
    if (num_opponents <= 0) num_opponents = 1;

    bool used_base[52] = {false};
    used_base[h0] = true;
    used_base[h1] = true;
    for (int i = 0; i < board_len; ++i) {
        if (board[i] >= 0 && board[i] < 52) used_base[board[i]] = true;
    }

    int rem_deck[52];
    int rem_len = 0;
    for (int c = 0; c < 52; ++c) {
        if (!used_base[c]) rem_deck[rem_len++] = c;
    }

    // Pre-build weighted combo list for primary opponent if range_weights provided
    struct WCombo { uint8_t c1, c2; double cum_w; };
    std::vector<WCombo> wcombos;
    double total_w = 0.0;
    if (range_weights != nullptr) {
        wcombos.reserve(512);
        int idx = 0;
        for (int c1 = 0; c1 < 51; ++c1) {
            for (int c2 = c1 + 1; c2 < 52; ++c2, ++idx) {
                if (used_base[c1] || used_base[c2]) continue;
                float w = range_weights[idx];
                if (w > 1e-6f) {
                    total_w += static_cast<double>(w);
                    wcombos.push_back({static_cast<uint8_t>(c1), static_cast<uint8_t>(c2), total_w});
                }
            }
        }
    }

    poker_cpp::FastRng rng(seed ? seed : 1337ULL);
    int need_board = 5 - board_len;
    double equity_sum = 0.0;

    int full_board[5];
    for (int i = 0; i < board_len; ++i) full_board[i] = board[i];

    for (int it = 0; it < iterations; ++it) {
        int o0_0 = -1, o0_1 = -1;
        if (!wcombos.empty()) {
            double rv = rng.next_double() * total_w;
            auto lit = std::lower_bound(
                wcombos.begin(), wcombos.end(), rv,
                [](const WCombo& a, double v) { return a.cum_w < v; }
            );
            if (lit == wcombos.end()) --lit;
            o0_0 = lit->c1;
            o0_1 = lit->c2;
        }

        // Sample remaining cards without collision
        int deck[52];
        int dlen = 0;
        for (int i = 0; i < rem_len; ++i) {
            int c = rem_deck[i];
            if (c != o0_0 && c != o0_1) deck[dlen++] = c;
        }

        int need_opp = (o0_0 >= 0) ? (num_opponents - 1) : num_opponents;
        int need_total = need_board + need_opp * 2;
        if (need_total > dlen) continue;

        for (int k = 0; k < need_total; ++k) {
            int j = k + rng.next_int(dlen - k);
            std::swap(deck[k], deck[j]);
        }

        for (int b = 0; b < need_board; ++b) {
            full_board[board_len + b] = deck[b];
        }

        uint32_t hero_score = poker_cpp::evaluate_7(
            h0, h1, full_board[0], full_board[1], full_board[2], full_board[3], full_board[4]
        );

        uint32_t best_opp = 0;
        if (o0_0 >= 0) {
            best_opp = poker_cpp::evaluate_7(
                o0_0, o0_1, full_board[0], full_board[1], full_board[2], full_board[3], full_board[4]
            );
        }
        int off = need_board;
        for (int op = 0; op < need_opp; ++op) {
            uint32_t sc = poker_cpp::evaluate_7(
                deck[off], deck[off + 1],
                full_board[0], full_board[1], full_board[2], full_board[3], full_board[4]
            );
            if (sc > best_opp) best_opp = sc;
            off += 2;
        }

        if (hero_score > best_opp) {
            equity_sum += 1.0;
        } else if (hero_score == best_opp) {
            equity_sum += 0.5;
        }
    }

    return equity_sum / static_cast<double>(iterations);
}

EXPORT void cpp_solve_postflop_subgame(
    const int* board,
    int board_len,
    int hero_c1,
    int hero_c2,
    int hero_is_oop,
    double pot,
    double eff_stack,
    double to_call,
    int hero_street_bet,
    int min_raise_add,
    const float* range_p0,
    const float* range_p1,
    int max_iters,
    double target_exploitability_pct,
    poker_cpp::SubgameResult* out_result
) {
    poker_cpp::PostflopSubgameSolver solver;
    *out_result = solver.solve(
        board, board_len, hero_c1, hero_c2, hero_is_oop,
        pot, eff_stack, to_call, hero_street_bet, min_raise_add,
        range_p0, range_p1, max_iters, target_exploitability_pct
    );
}

typedef void (*CppProgressCb)(int64_t done, int64_t total, int infosets);

EXPORT int cpp_mccfr_train(
    const char* checkpoint_path,
    const char* blueprint_json_path,
    int64_t iterations,
    int num_threads,
    uint64_t seed,
    int reset_from_scratch,
    CppProgressCb progress_cb,
    poker_cpp::MCCFRTrainStats* out_stats
) {
    poker_cpp::CppMCCFRTrainer trainer;
    if (!reset_from_scratch && checkpoint_path && checkpoint_path[0] != '\0') {
        trainer.load_checkpoint(checkpoint_path);
    }
    auto st = trainer.train_parallel(iterations, num_threads, seed, progress_cb);
    bool ok_ckpt = true;
    bool ok_json = true;
    if (checkpoint_path && checkpoint_path[0] != '\0') {
        ok_ckpt = trainer.save_checkpoint(checkpoint_path);
    }
    if (blueprint_json_path && blueprint_json_path[0] != '\0') {
        ok_json = trainer.export_blueprint_json(blueprint_json_path);
    }
    if (out_stats) *out_stats = st;
    return (ok_ckpt && ok_json) ? 1 : 0;
}

// ======================= v4 PLURIBUS-CLASS EXPORTS =======================

EXPORT int cpp_preflop_exact_169(int c1, int c2) {
    return poker_cpp::preflop_exact_169(c1, c2);
}

EXPORT void cpp_postflop_bucket_2d_64(
    int c1,
    int c2,
    const int* board,
    int board_len,
    int* out_bucket,
    int* out_tex
) {
    auto meta = poker_cpp::compute_board_meta(board, board_len);
    *out_bucket = poker_cpp::postflop_bucket_2d_64(c1, c2, board, meta);
    *out_tex = meta.tex_bucket;
}

EXPORT int cpp_v4_train(
    const char* checkpoint_path,
    int64_t iterations,
    int num_threads,
    uint64_t seed,
    int reset_from_scratch,
    poker_cpp::V4TrainStats* out_stats
) {
    std::lock_guard<std::mutex> lock(poker_cpp::global_v4_mutex());
    auto& trainer = poker_cpp::global_v4_store();
    if (reset_from_scratch) {
        trainer.nodes.clear();
        trainer.total_iterations = 0;
        trainer.avg_regret = 0.0;
        trainer.strategy_delta = 0.0;
    } else if (trainer.nodes.empty() && checkpoint_path && checkpoint_path[0] != '\0') {
        trainer.load_checkpoint(checkpoint_path);
    }
    auto st = trainer.train_parallel(iterations, num_threads, seed);
    bool ok = true;
    if (checkpoint_path && checkpoint_path[0] != '\0') {
        ok = trainer.save_checkpoint(checkpoint_path);
    }
    if (out_stats) *out_stats = st;
    return ok ? 1 : 0;
}

EXPORT int cpp_v4_load(
    const char* checkpoint_path,
    poker_cpp::V4TrainStats* out_stats
) {
    std::lock_guard<std::mutex> lock(poker_cpp::global_v4_mutex());
    auto& trainer = poker_cpp::global_v4_store();
    bool ok = (checkpoint_path && checkpoint_path[0] != '\0')
        ? trainer.load_checkpoint(checkpoint_path)
        : false;
    if (out_stats) {
        out_stats->total_iterations = trainer.total_iterations;
        out_stats->iterations_added = 0;
        out_stats->infosets = static_cast<int>(trainer.nodes.size());
        out_stats->avg_regret = trainer.avg_regret;
        out_stats->strategy_delta = trainer.strategy_delta;
        out_stats->elapsed_seconds = 0.0;
        out_stats->threads_used = 1;
    }
    return ok ? 1 : 0;
}

EXPORT void cpp_v4_query(
    int street,
    int role,
    int bucket,
    int tex,
    int prior_agg,
    int spr_bucket,
    uint32_t legal_mask,
    uint32_t hist_packed,
    int hist_len,
    poker_cpp::V4QueryResult* out_res
) {
    std::lock_guard<std::mutex> lock(poker_cpp::global_v4_mutex());
    const auto& trainer = poker_cpp::global_v4_store();
    *out_res = trainer.query(
        street, role, bucket, tex, prior_agg, spr_bucket,
        legal_mask, hist_packed, hist_len
    );
}

EXPORT void cpp_solve_flop_depth_limited(
    const int* board,
    int board_len,
    int hero_c1,
    int hero_c2,
    int hero_is_oop,
    double pot,
    double eff_stack,
    double to_call,
    int hero_street_bet,
    int min_raise_add,
    const float* range_p0,
    const float* range_p1,
    int max_iters,
    double target_exploitability_pct,
    const float* leaf_cfv_p0,
    const float* leaf_cfv_p1,
    poker_cpp::SubgameResult* out_result
) {
    poker_cpp::PostflopSubgameSolver solver;
    *out_result = solver.solve(
        board, board_len, hero_c1, hero_c2, hero_is_oop,
        pot, eff_stack, to_call, hero_street_bet, min_raise_add,
        range_p0, range_p1, max_iters, target_exploitability_pct,
        leaf_cfv_p0, leaf_cfv_p1
    );
}

// Exact 188-float feature encoder for CFV Value Network (shared by C++ dataset generator & live RTX 4060 inference!):
// [0..51]   : 52-dim board one-hot
// [52..59]  : 8 scalar features: board_len/5, log(1+pot/10)/5, log(1+spr)/3, tex/3, paired, max_suit/4, top_rank/12, hero_is_ip
// [60..123] : 64-dim P0 2D-bucket range distribution (normalized)
// [124..187]: 64-dim P1 2D-bucket range distribution (normalized)
static inline void encode_cfv_features_impl(
    const int* board,
    int board_len,
    double pot,
    double eff_stack,
    int hero_is_ip,
    const float* range_p0,
    const float* range_p1,
    float* out_x
) {
    std::memset(out_x, 0, sizeof(float) * 188);
    bool on_board[52] = {false};
    for (int i = 0; i < board_len; ++i) {
        if (board[i] >= 0 && board[i] < 52) {
            out_x[board[i]] = 1.0f;
            on_board[board[i]] = true;
        }
    }
    auto bm = poker_cpp::compute_board_meta(board, board_len);
    double spr = (pot > 0.0) ? (eff_stack / pot) : 10.0;
    out_x[52] = static_cast<float>(board_len) / 5.0f;
    out_x[53] = static_cast<float>(std::log(1.0 + std::max(0.0, pot) / 10.0) / 5.0);
    out_x[54] = static_cast<float>(std::log(1.0 + std::max(0.0, spr)) / 3.0);
    out_x[55] = static_cast<float>(bm.tex_bucket) / 3.0f;
    out_x[56] = bm.paired ? 1.0f : 0.0f;
    out_x[57] = static_cast<float>(bm.max_suit) / 4.0f;
    out_x[58] = static_cast<float>(bm.top_rank) / 12.0f;
    out_x[59] = hero_is_ip ? 1.0f : 0.0f;

    float b0[64] = {0.0f};
    float b1[64] = {0.0f};
    float s0 = 0.0f, s1 = 0.0f;
    int idx = 0;
    for (int c1 = 0; c1 < 51; ++c1) {
        for (int c2 = c1 + 1; c2 < 52; ++c2, ++idx) {
            if (on_board[c1] || on_board[c2]) continue;
            float w0 = range_p0 ? std::max(0.0f, range_p0[idx]) : 1.0f;
            float w1 = range_p1 ? std::max(0.0f, range_p1[idx]) : 1.0f;
            if (w0 <= 1e-6f && w1 <= 1e-6f) continue;
            int b = poker_cpp::postflop_bucket_2d_64(c1, c2, board, bm);
            b0[b] += w0;
            b1[b] += w1;
            s0 += w0;
            s1 += w1;
        }
    }
    if (s0 > 1e-6f) {
        float inv = 1.0f / s0;
        for (int b = 0; b < 64; ++b) out_x[60 + b] = b0[b] * inv;
    }
    if (s1 > 1e-6f) {
        float inv = 1.0f / s1;
        for (int b = 0; b < 64; ++b) out_x[124 + b] = b1[b] * inv;
    }
}

EXPORT void cpp_encode_cfv_features(
    const int* board,
    int board_len,
    double pot,
    double eff_stack,
    int hero_is_ip,
    const float* range_p0,
    const float* range_p1,
    float* out_x
) {
    encode_cfv_features_impl(board, board_len, pot, eff_stack, hero_is_ip, range_p0, range_p1, out_x);
}

// 14-Core OpenMP Turn DCFR Ground-Truth CFV Dataset Generator for RTX 4060 PyTorch training!
EXPORT int cpp_generate_turn_cfv_dataset(
    int num_samples,
    int dcfr_iters,
    int num_threads,
    uint64_t seed,
    float* X_out,   // size num_samples * 188
    float* Y_out,   // size num_samples * 64
    float* M_out    // size num_samples * 64
) {
    if (num_samples <= 0) return 0;
    if (dcfr_iters <= 0) dcfr_iters = 45;
    if (num_threads <= 0) num_threads = std::max(1, omp_get_max_threads() - 2);
    num_threads = std::min(num_threads, 32);

    int ok_count = 0;
    #pragma omp parallel num_threads(num_threads) reduction(+:ok_count)
    {
        int tid = omp_get_thread_num();
        poker_cpp::FastRng rng(seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(tid + 1)));
        int deck[52];
        for (int i = 0; i < 52; ++i) deck[i] = i;
        float r0[1326];
        float r1[1326];
        poker_cpp::PostflopSubgameSolver solver;

        #pragma omp for schedule(dynamic, 4)
        for (int s = 0; s < num_samples; ++s) {
            // Deal 4 random Turn board cards
            for (int k = 0; k < 4; ++k) {
                int j = k + rng.next_int(52 - k);
                std::swap(deck[k], deck[j]);
            }
            int board[4] = {deck[0], deck[1], deck[2], deck[3]};

            // Sample realistic pot (30..350) & SPR (0.8..12.0)
            double pot = 30.0 + rng.next_double() * 240.0;
            double spr = 0.8 + std::pow(rng.next_double(), 1.6) * 11.0;
            double eff_stack = std::max(25.0, pot * spr);

            // Sample realistic belief ranges (polarized / condensed / wide / tight) using preflop_bucket + noise
            int thresh0 = 3 + rng.next_int(9); // keep top ~25%..80% hands
            int thresh1 = 3 + rng.next_int(9);
            int idx = 0;
            for (int c1 = 0; c1 < 51; ++c1) {
                for (int c2 = c1 + 1; c2 < 52; ++c2, ++idx) {
                    int pb = poker_cpp::preflop_bucket(c1, c2); // 0..15
                    double p0 = (pb >= thresh0) ? (0.35 + 0.65 * rng.next_double()) : (rng.next_double() < 0.12 ? 0.2 : 0.0);
                    double p1 = (pb >= thresh1) ? (0.35 + 0.65 * rng.next_double()) : (rng.next_double() < 0.12 ? 0.2 : 0.0);
                    r0[idx] = static_cast<float>(p0);
                    r1[idx] = static_cast<float>(p1);
                }
            }

            float* x_ptr = X_out + static_cast<size_t>(s) * 188;
            float* y_ptr = Y_out + static_cast<size_t>(s) * 64;
            float* m_ptr = M_out + static_cast<size_t>(s) * 64;

            encode_cfv_features_impl(board, 4, pot, eff_stack, 0, r0, r1, x_ptr);
            if (solver.solve_turn_cfv_64(board, pot, eff_stack, r0, r1, dcfr_iters, y_ptr, m_ptr)) {
                ++ok_count;
            }
        }
    }
    return ok_count;
}

// ======================= v5 NATIVE 6-MAX PLURIBUS & ReBeL-1326 EXPORTS =======================

EXPORT int cpp_v5_6max_train(
    const char* checkpoint_path,
    int64_t iterations,
    int num_threads,
    uint64_t seed,
    int reset_from_scratch,
    poker_cpp::V4TrainStats* out_stats
) {
    std::lock_guard<std::mutex> lock(poker_cpp::global_v5_6max_mutex());
    auto& trainer = poker_cpp::global_v5_6max_store();
    if (reset_from_scratch) {
        trainer.nodes.clear();
        trainer.total_iterations = 0;
        trainer.avg_regret = 0.0;
        trainer.strategy_delta = 0.0;
    } else if (trainer.nodes.empty() && checkpoint_path && checkpoint_path[0] != '\0') {
        trainer.load_checkpoint(checkpoint_path);
    }
    auto st = trainer.train_parallel(iterations, num_threads, seed);
    bool ok = true;
    if (checkpoint_path && checkpoint_path[0] != '\0') {
        ok = trainer.save_checkpoint(checkpoint_path);
    }
    if (out_stats) *out_stats = st;
    return ok ? 1 : 0;
}

EXPORT int cpp_v5_6max_load(
    const char* checkpoint_path,
    poker_cpp::V4TrainStats* out_stats
) {
    std::lock_guard<std::mutex> lock(poker_cpp::global_v5_6max_mutex());
    auto& trainer = poker_cpp::global_v5_6max_store();
    bool ok = (checkpoint_path && checkpoint_path[0] != '\0')
        ? trainer.load_checkpoint(checkpoint_path)
        : false;
    if (out_stats) {
        out_stats->total_iterations = trainer.total_iterations;
        out_stats->iterations_added = 0;
        out_stats->infosets = static_cast<int>(trainer.nodes.size());
        out_stats->avg_regret = trainer.avg_regret;
        out_stats->strategy_delta = trainer.strategy_delta;
        out_stats->elapsed_seconds = 0.0;
        out_stats->threads_used = 1;
    }
    return ok ? 1 : 0;
}

EXPORT void cpp_v5_6max_query(
    int street,
    int pos,
    int active_bucket,
    int bucket,
    int tex,
    int spr_bucket,
    int pot_type,
    uint32_t legal_mask,
    uint32_t hist_packed,
    int hist_len,
    poker_cpp::V4QueryResult* out_res
) {
    std::lock_guard<std::mutex> lock(poker_cpp::global_v5_6max_mutex());
    const auto& trainer = poker_cpp::global_v5_6max_store();
    *out_res = trainer.query(
        street, pos, active_bucket, bucket, tex, spr_bucket, pot_type,
        legal_mask, hist_packed, hist_len
    );
}

EXPORT void cpp_solve_flop_depth_limited_1326(
    const int* board,
    int board_len,
    int hero_c1,
    int hero_c2,
    int hero_is_oop,
    double pot,
    double eff_stack,
    double to_call,
    int hero_street_bet,
    int min_raise_add,
    const float* range_p0,
    const float* range_p1,
    int max_iters,
    double target_exploitability_pct,
    const float* leaf_cfv_p0_1326,
    const float* leaf_cfv_p1_1326,
    poker_cpp::SubgameResult* out_result
) {
    poker_cpp::PostflopSubgameSolver solver;
    *out_result = solver.solve(
        board, board_len, hero_c1, hero_c2, hero_is_oop,
        pot, eff_stack, to_call, hero_street_bet, min_raise_add,
        range_p0, range_p1, max_iters, target_exploitability_pct,
        leaf_cfv_p0_1326, leaf_cfv_p1_1326, 1326
    );
}

// ReBeL-1326 exact 2,712-float feature encoder (ZERO bucket compression!):
// [0..51]     : 52-dim board one-hot
// [52..59]    : 8 scalar state/texture/SPR/pot/IP features
// [60..1385]  : 1,326-dim normalized P0 exact combo belief range
// [1386..2711]: 1,326-dim normalized P1 exact combo belief range
static inline void encode_rebel_1326_features_impl(
    const int* board,
    int board_len,
    double pot,
    double eff_stack,
    int hero_is_ip,
    const float* range_p0,
    const float* range_p1,
    float* out_x
) {
    std::memset(out_x, 0, sizeof(float) * 2712);
    bool on_board[52] = {false};
    for (int i = 0; i < board_len; ++i) {
        if (board[i] >= 0 && board[i] < 52) {
            out_x[board[i]] = 1.0f;
            on_board[board[i]] = true;
        }
    }
    auto bm = poker_cpp::compute_board_meta(board, board_len);
    double spr = (pot > 0.0) ? (eff_stack / pot) : 10.0;
    out_x[52] = static_cast<float>(board_len) / 5.0f;
    out_x[53] = static_cast<float>(std::log(1.0 + std::max(0.0, pot) / 10.0) / 5.0);
    out_x[54] = static_cast<float>(std::log(1.0 + std::max(0.0, spr)) / 3.0);
    out_x[55] = static_cast<float>(bm.tex_bucket) / 3.0f;
    out_x[56] = bm.paired ? 1.0f : 0.0f;
    out_x[57] = static_cast<float>(bm.max_suit) / 4.0f;
    out_x[58] = static_cast<float>(bm.top_rank) / 12.0f;
    out_x[59] = hero_is_ip ? 1.0f : 0.0f;

    float s0 = 0.0f, s1 = 0.0f;
    int idx = 0;
    for (int c1 = 0; c1 < 51; ++c1) {
        for (int c2 = c1 + 1; c2 < 52; ++c2, ++idx) {
            if (on_board[c1] || on_board[c2]) continue;
            float w0 = range_p0 ? std::max(0.0f, range_p0[idx]) : 1.0f;
            float w1 = range_p1 ? std::max(0.0f, range_p1[idx]) : 1.0f;
            out_x[60 + idx] = w0;
            out_x[1386 + idx] = w1;
            s0 += w0;
            s1 += w1;
        }
    }
    if (s0 > 1e-6f) {
        float inv = 1.0f / s0;
        for (int i = 0; i < 1326; ++i) out_x[60 + i] *= inv;
    }
    if (s1 > 1e-6f) {
        float inv = 1.0f / s1;
        for (int i = 0; i < 1326; ++i) out_x[1386 + i] *= inv;
    }
}

EXPORT void cpp_encode_rebel_1326_features(
    const int* board,
    int board_len,
    double pot,
    double eff_stack,
    int hero_is_ip,
    const float* range_p0,
    const float* range_p1,
    float* out_x
) {
    encode_rebel_1326_features_impl(board, board_len, pot, eff_stack, hero_is_ip, range_p0, range_p1, out_x);
}

// 14-Core OpenMP ReBeL Self-Play Turn DCFR Batch Solver:
// Takes N real self-play Turn belief states collected from 6-Max/HU self-play,
// solves exact 1,326-combo 48-river-runout Turn DCFR on all 14 cores,
// and fills X_out[N*2712], Y_out[N*1326], M_out[N*1326] directly for RTX 4060 PyTorch training!
EXPORT int cpp_solve_rebel_1326_batch(
    int num_samples,
    const int* boards_4,       // size num_samples * 4
    const float* pots,         // size num_samples
    const float* eff_stacks,   // size num_samples
    const float* ranges_p0,    // size num_samples * 1326
    const float* ranges_p1,    // size num_samples * 1326
    int dcfr_iters,
    int num_threads,
    float* X_out,              // size num_samples * 2712
    float* Y_out,              // size num_samples * 1326
    float* M_out               // size num_samples * 1326
) {
    if (num_samples <= 0) return 0;
    if (dcfr_iters <= 0) dcfr_iters = 40;
    if (num_threads <= 0) num_threads = std::max(1, omp_get_max_threads() - 2);
    num_threads = std::min(num_threads, 32);

    int ok_count = 0;
    #pragma omp parallel num_threads(num_threads) reduction(+:ok_count)
    {
        poker_cpp::PostflopSubgameSolver solver;
        #pragma omp for schedule(dynamic, 2)
        for (int s = 0; s < num_samples; ++s) {
            const int* b4 = boards_4 + static_cast<size_t>(s) * 4;
            double pot = static_cast<double>(pots[s]);
            double eff = static_cast<double>(eff_stacks[s]);
            const float* r0 = ranges_p0 + static_cast<size_t>(s) * 1326;
            const float* r1 = ranges_p1 + static_cast<size_t>(s) * 1326;

            float* x_ptr = X_out + static_cast<size_t>(s) * 2712;
            float* y_ptr = Y_out + static_cast<size_t>(s) * 1326;
            float* m_ptr = M_out + static_cast<size_t>(s) * 1326;

            encode_rebel_1326_features_impl(b4, 4, pot, eff, 0, r0, r1, x_ptr);
            if (solver.solve_turn_cfv_1326(b4, pot, eff, r0, r1, dcfr_iters, y_ptr, m_ptr)) {
                ++ok_count;
            }
        }
    }
    return ok_count;
}

// ======================= v6 COMPACT-PRO 6-MAX SWEET-SPOT EXPORTS =======================

EXPORT void cpp_postflop_bucket_v6_24(
    int c1,
    int c2,
    const int* board,
    int board_len,
    int* out_bucket,
    int* out_tex
) {
    auto meta = poker_cpp::compute_board_meta(board, board_len);
    *out_bucket = poker_cpp::postflop_bucket_v6_24(c1, c2, board, meta);
    *out_tex = meta.tex_bucket;
}

EXPORT int cpp_v6_train(
    const char* checkpoint_path,
    int64_t iterations,
    int num_threads,
    uint64_t seed,
    int reset_from_scratch,
    poker_cpp::V4TrainStats* out_stats
) {
    std::lock_guard<std::mutex> lock(poker_cpp::global_v6_mutex());
    auto& trainer = poker_cpp::global_v6_store();
    if (reset_from_scratch) {
        trainer.nodes.clear();
        trainer.total_iterations = 0;
        trainer.avg_regret = 0.0;
        trainer.strategy_delta = 0.0;
    } else if (trainer.nodes.empty() && checkpoint_path && checkpoint_path[0] != '\0') {
        trainer.load_checkpoint(checkpoint_path);
    }
    auto st = trainer.train_parallel(iterations, num_threads, seed);
    bool ok = true;
    if (checkpoint_path && checkpoint_path[0] != '\0') {
        ok = trainer.save_checkpoint(checkpoint_path);
    }
    if (out_stats) *out_stats = st;
    return ok ? 1 : 0;
}

EXPORT int cpp_v6_load(
    const char* checkpoint_path,
    poker_cpp::V4TrainStats* out_stats
) {
    std::lock_guard<std::mutex> lock(poker_cpp::global_v6_mutex());
    auto& trainer = poker_cpp::global_v6_store();
    bool ok = (checkpoint_path && checkpoint_path[0] != '\0')
        ? trainer.load_checkpoint(checkpoint_path)
        : false;
    if (out_stats) {
        out_stats->total_iterations = trainer.total_iterations;
        out_stats->iterations_added = 0;
        out_stats->infosets = static_cast<int>(trainer.nodes.size());
        out_stats->avg_regret = trainer.avg_regret;
        out_stats->strategy_delta = trainer.strategy_delta;
        out_stats->elapsed_seconds = 0.0;
        out_stats->threads_used = 1;
    }
    return ok ? 1 : 0;
}

EXPORT void cpp_v6_query(
    int street,
    int pos_or_ip,
    int multiway,
    int pot_3bp,
    int bucket,
    int tex,
    int spr_b,
    int facing_state,
    uint32_t legal_mask,
    poker_cpp::V4QueryResult* out_res
) {
    std::lock_guard<std::mutex> lock(poker_cpp::global_v6_mutex());
    const auto& trainer = poker_cpp::global_v6_store();
    *out_res = trainer.query(street, pos_or_ip, multiway, pot_3bp, bucket, tex, spr_b, facing_state, legal_mask);
}

} // extern "C"
