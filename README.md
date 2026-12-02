# NeonHoldem AI — No-Limit Texas Hold'em Poker Bot & GTO Coach

A full-stack No-Limit Texas Hold'em web application featuring a **Hybrid Pro + MCCFR+ GTO AI Engine**, a **Duplicate-Dealing Poker Elo Benchmark Arena**, an **Educational Math vs. GTO Coach**, and an offline **Local Ollama AI Chat Coach**.

Built with **Python (FastAPI)** and **React + TypeScript + Tailwind CSS**.

---

## Architecture Overview

```mermaid
flowchart LR
    UI["React + TypeScript UI\n(Lobby, Table, Coach, GTO Lab)"] -->|"REST + Streaming Proxy /api"| API["FastAPI Backend"]
    API --> Engine["Poker Engine\n(Bitmask 7-Card Eval + NLHE State Machine)"]
    API --> Bot["Hybrid Pro + MCCFR+ Bot\n(600k Blueprint + EV Mini-Solver + Bayesian Exploit)"]
    API --> Arena["Duplicate Elo Benchmark Arena\n(Mirrored Dealing + MLE Elo Solver)"]
    API --> Coach["Educational Coach\n(Exact Outs, 4-2 Rule, Math EV, MDF)"]
    Coach -->|"Grounded Prompt + NDJSON Stream"| Ollama["Local Ollama LLM\n(e.g. qwen2.5:7b on GPU)"]
```

---

## Key Features

### 1. Full No-Limit Texas Hold'em Engine
- **Fast Bitmask 5/6/7-Card Evaluator** (`backend/poker_engine/evaluator.py`): Precomputed 8,192-entry bitmask lookup tables handling wheels (`A-2-3-4-5`), 6/7-card flushes, two-trips full houses, and 3-pair kickers.
- **Complete Table State Machine** (`backend/poker_engine/game.py`):
  - **1v1 Heads-Up** (Dealer posts SB and acts first preflop; BB acts first postflop) & **6-Max** (`UTG` -> `HJ` -> `CO` -> `BTN` -> `SB` -> `BB`).
  - Exact side pots, dead money handling, split pots with clockwise odd-chip rule, short all-in non-reopening rule, auto-runout, and rebuys.

### 2. Multi-Core MCCFR+ GTO & Hybrid Pro Bot AI
- **External Sampling MCCFR+ (Linear CFR)** (`backend/bot_ai/mccfr.py`): Zero-allocation bitmask postflop bucketing + multi-core parallel training (`ProcessPoolExecutor`) with **exact pickle checkpointing** (`mccfr_checkpoint.pkl`) so regret and strategy sums resume without loss.
- **Analytical Postflop EV Mini-Solver & Range Narrowing** (`backend/bot_ai/hybrid_bot.py`, `backend/bot_ai/equity.py`): Evaluates chip EV across candidate bet/raise sizes with MDF-based fold equity, calling-range selection penalties, EV blunder guardrails, and Monte Carlo range-vs-hand equity.
- **4 Bot Profiles & Real-Time Opponent Modeling** (`backend/bot_ai/profiles.py`, `backend/bot_ai/opponent_model.py`):
  - `GTO Pro` (MCCFR+ Blueprint + EV Mini-Solver + Exploit)
  - `TAG Köpekbalığı` (Tight-Aggressive)
  - `LAG Avcı` (Loose-Aggressive)
  - `Calling Station`
  - Bayesian-smoothed live HUD stats (`VPIP`, `PFR`, `3-Bet`, `Fold-to-Bet`, `AF`) adapting bluff frequency and thin value betting dynamically.

### 3. Duplicate-Dealing Poker Elo Benchmark Arena
- **Variance-Reduced Duplicate Dealing** (`backend/bot_ai/benchmark.py`): Plays mirrored pairs with identical deck seeds and swapped seats against a 5-opponent anchor pool (`Random Bot`, `Calling Station`, `TAG`, `LAG`, and frozen `v1 120k GTO Snapshot`).
- Computes **BB/100 ± 95% CI**, **mbb/h**, and Maximum-Likelihood **Poker Elo** ratings, persisted in `backend/data/benchmark_history.json`.

### 4. Educational Coach & Local Ollama AI Chat
- **Live Coach (`Koç` tab)**: Side-by-side **Pure Math EV** vs. **Bot GTO Output**, deduplicated **Exact Out Counter** + **4-2 Rule**, bet sizing EV formulas (`1/3 Pot`, `2/3 Pot`, `Pot`), and GTO factors (`MCCFR+`, `MDF`, `IP/OOP`, `Exploit`).
- **Offline Streaming Chat (`Sohbet` tab)** (`backend/bot_ai/ollama_coach.py`): Streams Turkish coaching answers live from local **Ollama** (`keep_alive: 30m`) grounded in the exact cards, equity, outs, and EV numbers of the current hand.
- **Action Timeline (`Akış`), Post-Hand X-Ray (`Analiz`), Hand History Replay & Web Audio SFX**.

---

## Verified Training & Elo Benchmark Results

Pre-trained blueprint included in the repository (`backend/data/mccfr_blueprint.json` & `mccfr_checkpoint.pkl`):
- **Training:** `600,000` External Sampling MCCFR+ iterations across 8 CPU cores (`163.4s`) · `3,494` infosets · `avg_regret: 0.056268`.
- **Duplicate Elo Benchmark (`500 pairs/opponent = 5,000 hands`, `4.92s`):**
  - **Poker Elo:** **`1614` (Pro)** · **Overall:** **`+111.36 BB/100`** (`+1113.6 mbb/h`)

| Anchor Opponent | Anchor Elo | Hands | Winrate (BB/100 ± 95% CI) | mbb/h | Result |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Random Bot | 800 | 1,000 | `+405.37 ± 167.55` | `+4053.7` | Net Galibiyet |
| Calling Station | 1100 | 1,000 | `+45.72 ± 98.33` | `+457.2` | Üstün |
| TAG Köpekbalığı | 1350 | 1,000 | `+11.32 ± 127.87` | `+113.2` | Üstün |
| LAG Avcı | 1400 | 1,000 | `+72.45 ± 154.69` | `+724.5` | Üstün |
| Eski GTO v1 (120k) | 1550 | 1,000 | `+21.93 ± 150.85` | `+219.3` | Üstün |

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

- **Run all tests (19 tests):**
  ```powershell
  .\backend\.venv\Scripts\python.exe -m pytest backend\tests -v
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
│   ├── poker_engine/            # Card encoding, bitmask evaluator, NLHE table state machine
│   ├── bot_ai/                  # MCCFR+ trainer, EV mini-solver, benchmark, coach, Ollama
│   ├── storage/                 # Hand history JSON persistence
│   ├── data/                    # Pre-trained 600k blueprint, checkpoint, benchmark history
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
