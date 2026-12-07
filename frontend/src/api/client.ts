import type {
  BenchmarkStatus,
  BlueprintInfo,
  BotProfileInfo,
  ChatMessage,
  CoachAdvice,
  CoachChatResponse,
  DeepAnalysisResult,
  DeepSolverStatus,
  GameResponse,
  HistoryDetail,
  HistorySummary,
  LeakEntry,
  LeaksResponse,
  MccfrStatus,
  OllamaStatus,
  SixMaxPreset,
} from '../types/poker';

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {
      // ignore json parse error
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () =>
    request<{
      status: string;
      blueprint: BlueprintInfo;
      latest_elo: number | null;
      latest_tier: string | null;
    }>('/api/health'),

  profiles: () =>
    request<{ profiles: BotProfileInfo[]; six_max_presets: SixMaxPreset[] }>('/api/profiles'),

  newGame: (payload: {
    mode: 'heads_up' | 'six_max';
    small_blind: number;
    big_blind: number;
    starting_stack: number;
    hero_name: string;
    hu_profile: string;
    six_max_preset: string;
    custom_bots?: { name: string; profile: string }[];
  }) =>
    request<GameResponse>('/api/game/new', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getGame: (gameId: string) => request<GameResponse>(`/api/game/${gameId}`),

  submitAction: (gameId: string, action: string, amount = 0) =>
    request<GameResponse>(`/api/game/${gameId}/action`, {
      method: 'POST',
      body: JSON.stringify({ action, amount }),
    }),

  nextHand: (gameId: string) =>
    request<GameResponse>(`/api/game/${gameId}/next-hand`, { method: 'POST' }),

  rebuy: (gameId: string, amount?: number) =>
    request<{ game_id: string; added: number; state: GameResponse['state'] }>(
      `/api/game/${gameId}/rebuy`,
      {
        method: 'POST',
        body: JSON.stringify({ amount: amount ?? null }),
      }
    ),

  getCoach: (gameId: string) => request<CoachAdvice>(`/api/game/${gameId}/coach`),

  listHistory: () => request<{ hands: HistorySummary[] }>('/api/history'),

  getHistoryDetail: (handId: string) => request<HistoryDetail>(`/api/history/${handId}`),

  startTraining: (iterations: number) =>
    request<{ started: boolean; target: number; workers: number }>('/api/mccfr/train', {
      method: 'POST',
      body: JSON.stringify({ iterations }),
    }),

  getTrainingStatus: () => request<MccfrStatus>('/api/mccfr/status'),

  startBenchmark: (pairs_per_opponent: number, mode: '6max_v6' | 'heads_up' = '6max_v6') =>
    request<{ started: boolean; pairs_per_opponent: number; mode: string }>('/api/benchmark/run', {
      method: 'POST',
      body: JSON.stringify({ pairs_per_opponent, mode }),
    }),

  getBenchmarkStatus: () => request<BenchmarkStatus>('/api/benchmark/status'),

  getOllamaStatus: () => request<OllamaStatus>('/api/ollama/status'),

  chatWithCoach: (gameId: string, message: string, history: ChatMessage[], model?: string) =>
    request<CoachChatResponse>(`/api/game/${gameId}/chat`, {
      method: 'POST',
      body: JSON.stringify({ message, history, model: model || null }),
    }),

  streamChatWithCoach: async (
    gameId: string,
    message: string,
    history: ChatMessage[],
    model: string | undefined,
    onChunk: (chunk: string) => void
  ): Promise<void> => {
    const res = await fetch(`/api/game/${gameId}/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, history, model: model || null }),
    });
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        msg = err.detail || msg;
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    if (!res.body) {
      throw new Error('Akış desteklenmiyor');
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value) {
        onChunk(decoder.decode(value, { stream: true }));
      }
    }
    const tail = decoder.decode();
    if (tail) onChunk(tail);
  },

  getLeaks: (severity = 'all', street = 'all') =>
    request<LeaksResponse>(`/api/leaks?severity=${severity}&street=${street}`),

  deepSolveLeak: (leakId: string) =>
    request<{ leak: LeakEntry; deep_analysis: DeepAnalysisResult }>(`/api/leaks/${leakId}/deep-solve`, {
      method: 'POST',
    }),

  deleteLeak: (leakId: string) =>
    request<{ deleted: boolean; id: string }>(`/api/leaks/${leakId}`, {
      method: 'DELETE',
    }),

  clearLeaks: () =>
    request<{ removed: number }>('/api/leaks/clear', {
      method: 'POST',
    }),

  getDeepSolverStatus: () => request<DeepSolverStatus>('/api/solver/status'),

  texasSolveLive: (gameId: string) =>
    request<DeepAnalysisResult>(`/api/game/${gameId}/texas-solve`, {
      method: 'POST',
    }),
};
