#include "eval.hpp"
#include "mccfr_engine.hpp"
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
    return 3;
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

} // extern "C"
