import type {
  BenchmarkStatus,
  BlueprintInfo,
  BotProfileInfo,
  ChatMessage,
  CoachAdvice,
  CoachChatResponse,
  CurriculumModule,
  GameResponse,
  HistoryDetail,
  HistorySummary,
  MccfrStatus,
  OllamaStatus,
  SixMaxPreset,
  StudyChartData,
  StudyDrillQuestion,
  StudyHandState,
  StudyMistakesResponse,
  StudySpotSummary,
  StudyStreetGrade,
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

  startBenchmark: (pairs_per_opponent: number) =>
    request<{ started: boolean; pairs_per_opponent: number }>('/api/benchmark/run', {
      method: 'POST',
      body: JSON.stringify({ pairs_per_opponent }),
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

  getStudySpots: () => request<{ spots: StudySpotSummary[] }>('/api/study/spots'),

  getStudyCurriculum: () => request<{ modules: CurriculumModule[] }>('/api/study/curriculum'),

  getStudyChart: (spotId: string) => request<StudyChartData>(`/api/study/chart/${spotId}`),

  resolveStudyChart: (
    hero_pos: string,
    villain_pos: string | null,
    action_type: string,
    players_mode: '2way' | '3way' = '2way'
  ) => {
    const qs = new URLSearchParams({
      hero_pos,
      action_type,
      players_mode,
      ...(villain_pos ? { villain_pos } : {}),
    });
    return request<StudyChartData>(`/api/study/resolve-chart?${qs.toString()}`);
  },

  getPreflopDrill: (spotId: string) => request<StudyDrillQuestion>(`/api/study/drill/preflop/${spotId}`),

  getModuleDrill: (moduleId: string) => request<StudyDrillQuestion>(`/api/study/drill/module/${moduleId}`),

  getVisualDrill: (cfg: {
    hero_pos: string;
    villain_pos: string | null;
    starting_spot: string;
    action_type: string;
  }) =>
    request<StudyDrillQuestion>('/api/study/drill/visual', {
      method: 'POST',
      body: JSON.stringify(cfg),
    }),

  getRiverDrill: () => request<StudyDrillQuestion>('/api/study/drill/river'),

  recordStudyAttempt: (payload: Record<string, unknown>) =>
    request<{ attempt_id: string; created_mistake_id: string | null; resolved_mistake_id: string | null }>(
      '/api/study/record',
      {
        method: 'POST',
        body: JSON.stringify(payload),
      }
    ),

  getStudyMistakes: (filterMode: 'all' | 'unresolved' | 'game' | 'drill' = 'all') =>
    request<StudyMistakesResponse>(`/api/study/mistakes?filter_mode=${filterMode}`),

  deleteStudyMistake: (mistakeId: string) =>
    request<{ deleted: boolean; id: string }>(`/api/study/mistakes/${mistakeId}`, {
      method: 'DELETE',
    }),

  clearResolvedMistakes: () =>
    request<{ removed: number }>('/api/study/mistakes/clear-resolved', {
      method: 'POST',
    }),

  startStudyHand: (cfg: {
    hero_pos?: string;
    villain_pos?: string | null;
    starting_spot?: string;
    action_type?: string;
    players_mode?: '2way' | '3way';
    module_id?: string | null;
  }) =>
    request<StudyHandState>('/api/study/hand/start', {
      method: 'POST',
      body: JSON.stringify(cfg),
    }),

  submitStudyHandAction: (studyId: string, action: string, amount = 0) =>
    request<{ grade: StudyStreetGrade; state: StudyHandState }>(`/api/study/hand/${studyId}/action`, {
      method: 'POST',
      body: JSON.stringify({ action, amount }),
    }),
};
