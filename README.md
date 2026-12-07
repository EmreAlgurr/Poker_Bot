# HoldemGTO — Pluribus-Class No-Limit Texas Hold'em AI, EV Leak Finder & TexasSolver Integration

A full-stack No-Limit Texas Hold'em web application featuring a **C++20 OpenMP + PyTorch CUDA v4 ("Pluribus-Class") Poker AI Engine** (**169 Exact Preflop + 64 2D-Draw/Blocker Postflop Multi-Sizing MCCFR+ Blueprint**, **RTX 4060 PyTorch Residual Counterfactual Value Network** for **Depth-Limited Flop Subgame Search**, and **Exact 1,326-Combo Blocker-Aware Turn & River DCFR Subgame Solver**), an **EV-Based Leak Finder & Blunder Tracker (0% Rake)** with on-demand **TexasSolver CLI** deep postflop solving, a **Deterministic Duplicate-Dealing Poker Elo Benchmark Arena**, and an offline **Local Ollama AI Chat Coach**.

Built with **C++20 (OpenMP)**, **PyTorch (CUDA)**, **Python (FastAPI)**, and **React + TypeScript + Tailwind CSS**.

---

## Architecture Overview

```mermaid
flowchart LR
    UI["React + TypeScript UI\n(Lobby, Table, Coach, GTO Lab)"] -->|"REST + Streaming Proxy /api"| API["FastAPI Backend"]
    API --> Engine["Poker Engine\n(Bitmask 7-Card Eval + NLHE State Machine)"]
    API --> Bot["C++20 OpenMP + Hybrid Bot\n(5M Blueprint + Live DCFR Subgame Solver + 1326 Range Tracker)"]
    API --> Arena["Duplicate Elo Benchmark Arena\n(Fixed-Seed Mirrored Dealing + MLE Elo Solver)"]
    API --> Coach["Educational Coach\n(Exact Outs, 4-2 Rule, Math EV, Live C++ Exploitability)"]
    Coach -->|"Grounded Prompt + NDJSON Stream"| Ollama["Local Ollama LLM\n(e.g. qwen2.5:7b on GPU)"]
```

---

## Key Features

### 1. Full No-Limit Texas Hold'em Engine
- **Fast Bitmask 5/6/7-Card Evaluator** (`backend/poker_engine/evaluator.py`): Precomputed 8,192-entry bitmask lookup tables handling wheels (`A-2-3-4-5`), 6/7-card flushes, two-trips full houses, and 3-pair kickers.
- **Complete Table State Machine** (`backend/poker_engine/game.py`):
  - **1v1 Heads-Up** (Dealer posts SB and acts first preflop; BB acts first postflop) & **6-Max** (`UTG` -> `HJ` -> `CO` -> `BTN` -> `SB` -> `BB`).
  - Exact side pots, dead money handling, split pots with clockwise odd-chip rule, short all-in non-reopening rule, auto-runout, and rebuys.

### 2. C++20 OpenMP Engine, Live DCFR Subgame Solver & Hybrid Pro Bot AI
- **C++20 Multi-Core MCCFR+ Blueprint Trainer** (`backend/cpp_engine/mccfr_engine.hpp`, `backend/bot_ai/cpp_bridge.py`): Compiled with `-O3 -march=native -fopenmp` (~**1,000,000 hands/sec** on 14 CPU threads — ~270× faster than Python), 16-bucket preflop/postflop × 4-texture abstraction (`6,930` infosets), and lossless binary checkpointing (`cpp_mccfr_v3.bin`).
- **Real-Time Postflop DCFR Subgame Solver** (`backend/cpp_engine/subgame_solver.hpp`, `backend/bot_ai/range_tracker.py`): Solves exact **1,326-combo blocker-aware** Nash Equilibria on **Turn** (exact 44-river-runout average) and **River** using Discounted CFR (Brown & Sandholm 2019), reporting exact **Best-Response Exploitability (% of pot)** in `15–90 ms`.
- **4 Bot Profiles & Real-Time Opponent Modeling** (`backend/bot_ai/profiles.py`, `backend/bot_ai/opponent_model.py`):
  - `GTO Pro` (MCCFR+ Blueprint + EV Mini-Solver + Exploit)
  - `TAG Shark` (Tight-Aggressive)
  - `LAG Hunter` (Loose-Aggressive)
  - `Calling Station`
  - Bayesian-smoothed live HUD stats (`VPIP`, `PFR`, `3-Bet`, `Fold-to-Bet`, `AF`) adapting bluff frequency and thin value betting dynamically.

### 3. Duplicate-Dealing Poker Elo Benchmark Arena
- **Variance-Reduced Duplicate Dealing** (`backend/bot_ai/benchmark.py`): Plays mirrored pairs with identical deck seeds and swapped seats against a 5-opponent anchor pool (`Random Bot`, `Calling Station`, `TAG`, `LAG`, and frozen `v1 120k GTO Snapshot`).
- Computes **BB/100 ± 95% CI**, **mbb/h**, and Maximum-Likelihood **Poker Elo** ratings, persisted in `backend/data/benchmark_history.json`.

### 4. Educational Coach & Local Ollama AI Chat
- **Live Coach:** Side-by-side **Pure Math EV** vs. **Bot GTO Output**, deduplicated **Exact Out Counter** + **4-2 Rule**, bet sizing EV formulas (`1/3 Pot`, `2/3 Pot`, `Pot`), and GTO factors (`MCCFR+`, `MDF`, `IP/OOP`, `Exploit`).
- **Offline Streaming Chat** (`backend/bot_ai/ollama_coach.py`): Streams real-time coaching answers from local **Ollama** (`keep_alive: 30m`) grounded in the exact cards, equity, outs, and EV numbers of the current hand.
- **Action Timeline, Post-Hand X-Ray, Hand History Replay & Web Audio SFX**.

---

## Verified Training & Elo Benchmark Results

Pre-trained C++20 v3 blueprint included in the repository (`backend/data/mccfr_blueprint.json` & `cpp_mccfr_v3.bin`):
- **C++20 OpenMP Training:** **`5,000,000`** External Sampling MCCFR+ iterations across 14 CPU threads (`~12s` total, ~1M hands/sec) · `6,930` rich 16-bucket infosets · `avg_regret: 0.001742`.
- **Real-Time DCFR Subgame Solver:** Solves River (`~15–40 ms`) and Turn (`~50–150 ms`) to **`< 0.25% pot` exact Best-Response Nash Exploitability**.
- **Deterministic Duplicate Elo Benchmark (`seed=424242`, `500 pairs/opponent = 5,000 hands`):**
  - **Poker Elo:** **`1553` (Strong)** · **Overall:** **`+68.86 BB/100`** (`+688.6 mbb/h`)

| Anchor Opponent | Anchor Elo | Hands | Winrate (BB/100 ± 95% CI) | mbb/h | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Random Bot | 800 | 1,000 | `+203.36 ± 127.45` | `+2033.6` | Clear Win |
| Calling Station | 1100 | 1,000 | `+26.15 ± 55.20` | `+261.5` | Ahead |
| TAG Shark | 1350 | 1,000 | `+19.59 ± 53.55` | `+195.9` | Ahead |
| LAG Hunter | 1400 | 1,000 | `+96.64 ± 112.84` | `+966.4` | Ahead |
| Legacy GTO v1 (120k) | 1550 | 1,000 | `-1.43 ± 76.64` | `-14.3` | Even |

---

## Quick Start (Windows)

### Prerequisites
- **Python 3.12+**
- **Node.js 20+** & **npm**
- *(Optional, for local AI chat)* **[Ollama](https://ollama.com/)** with a local model (e.g. `qwen2.5:7b`)

### Setup & Launch

1. **Backend setup:**
   ```powershell
   python -m venv backend\.venv
   .\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
   ```

2. **Frontend setup:**
   ```powershell
   cd frontend
   npm install
   cd ..
   ```

3. **Run both servers with one command:**
   ```powershell
   .\start.ps1
   ```
   Open **`http://localhost:5173`** in your browser.

4. *(Optional)* **Enable offline AI Coach Chat:**
   ```powershell
   winget install Ollama.Ollama
   ollama pull qwen2.5:7b
   ```

---

## CLI Tools & Testing

- **Run all tests (23 tests):**
  ```powershell
  .\backend\.venv\Scripts\python.exe -m pytest backend\tests -v
  ```

- **Rebuild C++20 OpenMP DLL from source (MSYS2 MinGW64 `g++`):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File backend\cpp_engine\build.ps1
  ```

- **Resume MCCFR+ training (multi-core):**
  ```powershell
  .\backend\.venv\Scripts\python.exe backend\bot_ai\train_blueprint.py --iterations 200000 --workers 8
  ```

- **Run Duplicate Elo Benchmark:**
  ```powershell
  .\backend\.venv\Scripts\python.exe backend\bot_ai\benchmark.py --pairs 250
  ```

- **Build frontend production bundle:**
  ```powershell
  cd frontend
  npm run build
  ```

---

## Project Structure

```text
├── backend/
│   ├── main.py                  # FastAPI endpoints & streaming coach chat
│   ├── cpp_engine/              # C++20 OpenMP evaluator, DCFR subgame solver & MCCFR+ DLL
│   ├── poker_engine/            # Card encoding, bitmask evaluator, NLHE table state machine
│   ├── bot_ai/                  # C++ bridge, 1326 range tracker, hybrid bot, benchmark, coach, Ollama
│   ├── storage/                 # Hand history JSON persistence
│   ├── data/                    # Pre-trained 5M C++ blueprint, binary checkpoint, benchmark history
│   └── tests/                   # Pytest unit & API integration suites
├── frontend/
│   └── src/
│       ├── api/                 # Typed REST + NDJSON streaming client
│       ├── components/          # Lobby, PokerTable, PlayerSeat, CoachPanel, Modals
│       ├── types/               # TypeScript interfaces
│       └── utils/               # Web Audio API sound synthesizer
├── start.ps1                    # One-command launcher (FastAPI :8000 + Vite :5173)
└── README.md
```

---

## Author

- **Emre Algür** — [github.com/EmreAlgurr](https://github.com/EmreAlgurr)
