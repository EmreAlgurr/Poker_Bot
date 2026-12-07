#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace poker_cpp {

// Card encoding matches Python poker_engine/cards.py:
//   rank = card >> 2  (0='2' .. 12='A')
//   suit = card & 3   (0='c', 1='d', 2='h', 3='s')

struct EvalTables {
    std::array<uint8_t, 8192> straight_high{};
    std::array<uint32_t, 8192> top5_packed{};
    std::array<uint8_t, 8192> popcnt{};
    std::array<uint8_t, 169> preflop_bucket_16{};

    EvalTables() {
        for (uint32_t m = 0; m < 8192; ++m) {
            uint8_t pc = 0;
            uint32_t packed = 0;
            int found = 0;
            for (int r = 12; r >= 0; --r) {
                if (m & (1u << r)) {
                    ++pc;
                    if (found < 5) {
                        packed = (packed << 4) | static_cast<uint32_t>(r);
                        ++found;
                    }
                }
            }
            popcnt[m] = pc;
            top5_packed[m] = packed;

            uint8_t sh = 0;
            for (int top = 12; top >= 4; --top) {
                uint32_t sm = 0x1Fu << (top - 4);
                if ((m & sm) == sm) {
                    sh = static_cast<uint8_t>(top);
                    break;
                }
            }
            // Wheel A-2-3-4-5 -> bit 12 + bits 0..3 = 0x100F
            if (sh == 0 && (m & 0x100Fu) == 0x100Fu) {
                sh = 3; // 5-high straight
            }
            straight_high[m] = sh;
        }

        // Build 16-bucket preflop ranking matching Chen/GTO playability
        struct HandRankItem {
            int idx;
            double score;
        };
        std::array<HandRankItem, 169> items{};
        static constexpr double HIGH_VAL[13] = {
            1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0
        };
        int k = 0;
        for (int r1 = 0; r1 < 13; ++r1) {
            for (int r2 = 0; r2 < 13; ++r2) {
                // idx = r1 * 13 + r2: r1 == r2 -> pair, r1 > r2 -> suited, r1 < r2 -> offsuit
                int hi = std::max(r1, r2);
                int lo = std::min(r1, r2);
                bool is_pair = (r1 == r2);
                bool suited = (r1 > r2);
                double score = 0.0;
                if (is_pair) {
                    score = std::max(5.0, HIGH_VAL[hi] * 2.0);
                    if (hi == 3) score += 0.5;
                } else {
                    score = HIGH_VAL[hi];
                    if (suited) score += 2.2;
                    int gap = hi - lo - 1;
                    if (gap == 0) score += 0.4;
                    else if (gap == 1) score -= 1.0;
                    else if (gap == 2) score -= 2.0;
                    else if (gap == 3) score -= 4.0;
                    else score -= 5.0;
                    if (gap <= 1 && hi < 10) score += 1.0;
                    if (hi >= 8 && lo >= 8) score += 0.6;
                    if (hi == 12 && suited && lo <= 3) score += 0.8;
                }
                items[k] = {r1 * 13 + r2, score};
                ++k;
            }
        }
        std::sort(items.begin(), items.end(), [](const HandRankItem& a, const HandRankItem& b) {
            return a.score < b.score;
        });
        for (int i = 0; i < 169; ++i) {
            int b = (i * 16) / 169;
            if (b > 15) b = 15;
            preflop_bucket_16[items[i].idx] = static_cast<uint8_t>(b);
        }
    }
};

inline const EvalTables& tables() {
    static const EvalTables t;
    return t;
}

inline int preflop_bucket(int c1, int c2) {
    int r1 = c1 >> 2, s1 = c1 & 3;
    int r2 = c2 >> 2, s2 = c2 & 3;
    int hi = std::max(r1, r2);
    int lo = std::min(r1, r2);
    int idx = (r1 == r2) ? (hi * 13 + hi) : (s1 == s2 ? (hi * 13 + lo) : (lo * 13 + hi));
    return tables().preflop_bucket_16[idx];
}

// Evaluate 5, 6, or 7 cards. Higher uint32_t strictly means stronger poker hand.
inline uint32_t evaluate_cards(const int* cards, int n) {
    const auto& tbl = tables();
    uint32_t suit_masks[4] = {0, 0, 0, 0};
    uint8_t rank_cnt[13] = {0};
    uint32_t all_ranks = 0;

    for (int i = 0; i < n; ++i) {
        int c = cards[i];
        int r = c >> 2;
        int s = c & 3;
        uint32_t bit = 1u << r;
        suit_masks[s] |= bit;
        all_ranks |= bit;
        ++rank_cnt[r];
    }

    // Check flush & straight flush
    int flush_suit = -1;
    for (int s = 0; s < 4; ++s) {
        if (tbl.popcnt[suit_masks[s]] >= 5) {
            flush_suit = s;
            break;
        }
    }
    if (flush_suit >= 0) {
        uint32_t fm = suit_masks[flush_suit];
        uint8_t sf = tbl.straight_high[fm];
        if (sf > 0) {
            return (8u << 20) | sf;
        }
    }

    int quad = -1;
    int trip1 = -1, trip2 = -1;
    int pair1 = -1, pair2 = -1;
    for (int r = 12; r >= 0; --r) {
        uint8_t cnt = rank_cnt[r];
        if (cnt == 4) {
            quad = r;
        } else if (cnt == 3) {
            if (trip1 < 0) trip1 = r;
            else if (trip2 < 0) trip2 = r;
        } else if (cnt == 2) {
            if (pair1 < 0) pair1 = r;
            else if (pair2 < 0) pair2 = r;
        }
    }

    // Four of a kind
    if (quad >= 0) {
        int kicker = 0;
        for (int r = 12; r >= 0; --r) {
            if (r != quad && rank_cnt[r] > 0) {
                kicker = r;
                break;
            }
        }
        return (7u << 20) | (static_cast<uint32_t>(quad) << 4) | static_cast<uint32_t>(kicker);
    }

    // Full house
    if (trip1 >= 0 && (trip2 >= 0 || pair1 >= 0)) {
        int over_pair = std::max(trip2, pair1);
        return (6u << 20) | (static_cast<uint32_t>(trip1) << 4) | static_cast<uint32_t>(over_pair);
    }

    // Flush
    if (flush_suit >= 0) {
        return (5u << 20) | tbl.top5_packed[suit_masks[flush_suit]];
    }

    // Straight
    uint8_t st = tbl.straight_high[all_ranks];
    if (st > 0) {
        return (4u << 20) | st;
    }

    // Three of a kind
    if (trip1 >= 0) {
        int k1 = 0, k2 = 0, got = 0;
        for (int r = 12; r >= 0; --r) {
            if (r != trip1 && rank_cnt[r] > 0) {
                if (got == 0) k1 = r;
                else { k2 = r; break; }
                ++got;
            }
        }
        return (3u << 20) | (static_cast<uint32_t>(trip1) << 8) | (static_cast<uint32_t>(k1) << 4) | static_cast<uint32_t>(k2);
    }

    // Two pair
    if (pair1 >= 0 && pair2 >= 0) {
        int k1 = 0;
        for (int r = 12; r >= 0; --r) {
            if (r != pair1 && r != pair2 && rank_cnt[r] > 0) {
                k1 = r;
                break;
            }
        }
        return (2u << 20) | (static_cast<uint32_t>(pair1) << 8) | (static_cast<uint32_t>(pair2) << 4) | static_cast<uint32_t>(k1);
    }

    // One pair
    if (pair1 >= 0) {
        uint32_t kickers = 0;
        int got = 0;
        for (int r = 12; r >= 0; --r) {
            if (r != pair1 && rank_cnt[r] > 0) {
                kickers = (kickers << 4) | static_cast<uint32_t>(r);
                if (++got == 3) break;
            }
        }
        return (1u << 20) | (static_cast<uint32_t>(pair1) << 12) | kickers;
    }

    // High card
    return tbl.top5_packed[all_ranks];
}

// Fast 7-card direct overload
inline uint32_t evaluate_7(int c0, int c1, int c2, int c3, int c4, int c5, int c6) {
    int arr[7] = {c0, c1, c2, c3, c4, c5, c6};
    return evaluate_cards(arr, 7);
}

struct BoardMeta {
    int board_len;
    int top_rank;
    int second_rank;
    uint32_t board_rank_mask;
    uint8_t suit_counts[4];
    int max_suit;
    bool paired;
    int tex_bucket; // 0=dry, 1=paired, 2=two-tone/connected, 3=monotone/very wet
};

inline BoardMeta compute_board_meta(const int* board, int board_len) {
    BoardMeta m{};
    m.board_len = board_len;
    int r_cnt[13] = {0};
    int hi1 = -1, hi2 = -1;
    for (int i = 0; i < board_len; ++i) {
        int r = board[i] >> 2;
        int s = board[i] & 3;
        m.board_rank_mask |= (1u << r);
        ++m.suit_counts[s];
        if (++r_cnt[r] >= 2) m.paired = true;
        if (r > hi1) { hi2 = hi1; hi1 = r; }
        else if (r > hi2 && r != hi1) { hi2 = r; }
    }
    m.top_rank = hi1;
    m.second_rank = (hi2 >= 0) ? hi2 : hi1;
    m.max_suit = std::max({m.suit_counts[0], m.suit_counts[1], m.suit_counts[2], m.suit_counts[3]});

    // Check connectedness (3 ranks within a 5-rank window)
    bool connected = false;
    const auto& tbl = tables();
    for (int lo = 0; lo <= 8; ++lo) {
        if (tbl.popcnt[(m.board_rank_mask >> lo) & 0x1Fu] >= 3) {
            connected = true;
            break;
        }
    }

    if (m.max_suit >= 3) {
        m.tex_bucket = 3; // monotone / flush-possible
    } else if (m.paired) {
        m.tex_bucket = 1; // paired board
    } else if (m.max_suit == 2 || connected) {
        m.tex_bucket = 2; // two-tone or connected wet
    } else {
        m.tex_bucket = 0; // dry rainbow
    }
    return m;
}

// Rich 16-bucket postflop hand strength + draw abstraction (0..15)
// 0=air, 1=gutshot/A-high, 2=OESD, 3=flush draw, 4=combo draw,
// 5=low/under pair, 6=mid pair, 7=mid pair+draw,
// 8=weak top pair, 9=good top pair, 10=overpair/top pair+draw,
// 11=two pair, 12=trips/set, 13=straight, 14=flush, 15=full house+
inline int fast_postflop_bucket_with_meta(int h0, int h1, const int* board, const BoardMeta& m) {
    int cards[7];
    cards[0] = h0;
    cards[1] = h1;
    for (int i = 0; i < m.board_len; ++i) cards[2 + i] = board[i];
    uint32_t score = evaluate_cards(cards, 2 + m.board_len);
    int cat = static_cast<int>(score >> 20);

    // Detect draws on flop/turn
    bool flush_draw = false;
    bool oesd = false;
    bool gutshot = false;
    if (m.board_len < 5 && cat < 4) {
        int hs0 = h0 & 3, hs1 = h1 & 3;
        for (int s = 0; s < 4; ++s) {
            int cnt = m.suit_counts[s] + (hs0 == s ? 1 : 0) + (hs1 == s ? 1 : 0);
            if (cnt == 4 && (hs0 == s || hs1 == s)) {
                flush_draw = true;
                break;
            }
        }
        uint32_t all_rm = m.board_rank_mask | (1u << (h0 >> 2)) | (1u << (h1 >> 2));
        uint32_t ext = (all_rm << 1) | ((all_rm >> 12) & 1u); // bit 0 = low Ace
        const auto& tbl = tables();
        for (int lo = 0; lo <= 9; ++lo) {
            uint32_t w = (ext >> lo) & 0x1Fu;
            if (tbl.popcnt[w] == 4) {
                if ((w == 0x1Eu || w == 0x0Fu) && lo > 0 && lo < 9) {
                    oesd = true;
                    break;
                }
                gutshot = true;
            }
        }
    }

    if (cat >= 6) return 15; // full house / quads / SF
    if (cat == 5) return 14; // flush
    if (cat == 4) return 13; // straight
    if (cat == 3) return 12; // trips / set
    if (cat == 2) return 11; // two pair

    if (cat == 1) {
        int pair_rank = static_cast<int>((score >> 12) & 0xFu);
        int hr0 = h0 >> 2, hr1 = h1 >> 2;
        int kicker = (hr0 == pair_rank) ? hr1 : ((hr1 == pair_rank) ? hr0 : std::max(hr0, hr1));
        if (pair_rank > m.top_rank) return 10; // overpair
        if (pair_rank == m.top_rank) {
            if (flush_draw || oesd) return 10;
            return (kicker >= 9) ? 9 : 8; // good kicker (J+) vs weak kicker
        }
        if (pair_rank >= m.second_rank) {
            return (flush_draw || oesd) ? 7 : 6; // middle pair (+draw)
        }
        return (flush_draw || oesd) ? 7 : 5; // low/under pair
    }

    // High card + draws
    if (flush_draw && (oesd || gutshot)) return 4; // combo draw
    if (flush_draw) return 3;
    if (oesd) return 2;
    int hi_hole = std::max(h0 >> 2, h1 >> 2);
    if (gutshot || hi_hole == 12) return 1; // gutshot or Ace-high
    return 0; // pure air
}

// v4 Pluribus-Class: Exact 169 canonical preflop hand index (0..168) — ZERO preflop abstraction
// 0..12: pairs (22..AA), 13..90: suited (78), 91..168: offsuit (78)
inline int preflop_exact_169(int c1, int c2) {
    int r1 = c1 >> 2, r2 = c2 >> 2;
    int s1 = c1 & 3, s2 = c2 & 3;
    if (r1 == r2) return r1; // 0..12
    int hi = (r1 > r2) ? r1 : r2;
    int lo = (r1 > r2) ? r2 : r1;
    int pair_idx = (hi * (hi - 1)) / 2 + lo; // 0..77
    return (s1 == s2) ? (13 + pair_idx) : (91 + pair_idx);
}

// v4 Pluribus-Class: 2D Postflop Bucketing (64 buckets = 16 strength tiers x 4 draw/blocker tiers)
// Flop/Turn draw_tier: 0=none, 1=gutshot/backdoor-FD, 2=OESD/FD, 3=Nut-FD/Combo-Draw
// River blocker_tier:  0=none, 1=K/Q-blocker, 2=Ace-blocker, 3=Nut-Flush-Suit-Blocker
inline int postflop_bucket_2d_64(int h0, int h1, const int* board, const BoardMeta& m) {
    int cards[7];
    cards[0] = h0;
    cards[1] = h1;
    for (int i = 0; i < m.board_len; ++i) cards[2 + i] = board[i];
    uint32_t score = evaluate_cards(cards, 2 + m.board_len);
    int cat = static_cast<int>(score >> 20);
    int hr0 = h0 >> 2, hr1 = h1 >> 2;
    int hs0 = h0 & 3, hs1 = h1 & 3;
    int hi_hole = (hr0 > hr1) ? hr0 : hr1;

    // 1. Made-hand strength tier (0..15)
    int strength = 0;
    if (cat >= 6) {
        strength = 15; // Full house / Quads / SF
    } else if (cat == 5 || cat == 4) {
        strength = 14; // Flush / Straight
    } else if (cat == 3) {
        strength = 13; // Trips / Set
    } else if (cat == 2) {
        int hi_p = static_cast<int>((score >> 8) & 0xFu);
        strength = (hi_p >= m.top_rank) ? 12 : 11; // Top two pair vs bottom/mid two pair
    } else if (cat == 1) {
        int pair_rank = static_cast<int>((score >> 12) & 0xFu);
        int kicker = (hr0 == pair_rank) ? hr1 : ((hr1 == pair_rank) ? hr0 : hi_hole);
        if (pair_rank > m.top_rank) {
            strength = 10; // Overpair
        } else if (pair_rank == m.top_rank) {
            if (kicker >= 10) strength = 9;      // Top pair top kicker (Q/K/A)
            else if (kicker >= 7) strength = 8;  // Top pair medium kicker (9/T/J)
            else strength = 7;                   // Top pair weak kicker
        } else if (pair_rank >= m.second_rank) {
            strength = (kicker >= 10) ? 6 : 5;   // Middle pair good/weak kicker
        } else {
            strength = (kicker >= 10) ? 4 : 3;   // Low/under pair
        }
    } else {
        if (hi_hole == 12) strength = 2;         // Ace-high
        else if (hi_hole >= 10) strength = 1;    // K/Q-high
        else strength = 0;                       // Low air
    }

    // 2. Draw tier (Flop/Turn) or Blocker tier (River) (0..3)
    int aux = 0;
    if (m.board_len < 5) {
        bool flush_draw = false;
        bool nut_flush_draw = false;
        bool backdoor_fd = false;
        for (int s = 0; s < 4; ++s) {
            int in_hand = (hs0 == s ? 1 : 0) + (hs1 == s ? 1 : 0);
            int cnt = m.suit_counts[s] + in_hand;
            if (cnt == 4 && in_hand >= 1) {
                flush_draw = true;
                if ((hs0 == s && hr0 >= 11) || (hs1 == s && hr1 >= 11)) nut_flush_draw = true;
            } else if (m.board_len == 3 && cnt == 3 && in_hand == 2) {
                backdoor_fd = true;
            }
        }
        bool oesd = false;
        bool gutshot = false;
        if (cat < 4) {
            uint32_t all_rm = m.board_rank_mask | (1u << hr0) | (1u << hr1);
            uint32_t ext = (all_rm << 1) | ((all_rm >> 12) & 1u);
            const auto& tbl = tables();
            for (int lo = 0; lo <= 9; ++lo) {
                uint32_t w = (ext >> lo) & 0x1Fu;
                if (tbl.popcnt[w] == 4) {
                    if ((w == 0x1Eu || w == 0x0Fu) && lo > 0 && lo < 9) {
                        oesd = true;
                        break;
                    }
                    gutshot = true;
                }
            }
        }
        if ((flush_draw && (oesd || gutshot)) || nut_flush_draw) {
            aux = 3; // Combo draw or Nut Flush Draw
        } else if (flush_draw || oesd) {
            aux = 2; // Flush draw or OESD
        } else if (gutshot || backdoor_fd) {
            aux = 1; // Gutshot or Backdoor FD
        } else {
            aux = 0;
        }
    } else {
        // River: Blocker awareness (crucial for GTO river bluffing & hero-calling!)
        int dom_suit = -1;
        for (int s = 0; s < 4; ++s) {
            if (m.suit_counts[s] >= 3) { dom_suit = s; break; }
        }
        if (dom_suit >= 0 && ((hs0 == dom_suit && hr0 >= 11) || (hs1 == dom_suit && hr1 >= 11))) {
            aux = 3; // Holds Ace or King of the flush suit!
        } else if (hr0 == 12 || hr1 == 12) {
            aux = 2; // Holds Ace blocker
        } else if (hi_hole >= 10) {
            aux = 1; // Holds K or Q blocker
        } else {
            aux = 0;
        }
    }

    return (strength << 2) | (aux & 3);
}

} // namespace poker_cpp
