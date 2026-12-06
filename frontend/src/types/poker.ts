export type GameMode = 'heads_up' | 'six_max';
export type StreetPhase = 'idle' | 'preflop' | 'flop' | 'turn' | 'river' | 'showdown';
export type PlaybackSpeed = 'slow' | 'normal' | 'fast' | 'instant';

export interface BlueprintInfo {
  loaded: boolean;
  algorithm: string;
  total_iterations: number;
  infosets: number;
  avg_regret?: number;
  strategy_delta?: number;
  has_checkpoint?: boolean;
}

export interface BotProfileInfo {
  key: string;
  name_tr: string;
  subtitle_tr: string;
  description_tr: string;
  color: string;
  badge: string;
}

export interface SixMaxPreset {
  key: string;
  name_tr: string;
  description_tr: string;
  seats: { name: string; profile: string }[];
}

export interface LegalActions {
  can_fold: boolean;
  can_check: boolean;
  call_amount: number;
  can_bet: boolean;
  can_raise: boolean;
  min_raise_to: number;
  max_raise_to: number;
  current_bet: number;
  player_street_bet: number;
}

export interface SeatState {
  seat_idx: number;
  name: string;
  is_human: boolean;
  profile: string;
  position: string;
  chips: number;
  hole_cards: string[];
  has_cards: boolean;
  in_hand: boolean;
  folded: boolean;
  all_in: boolean;
  street_bet: number;
  total_contribution: number;
  last_action: string | null;
  last_action_amount: number;
  hand_description: string;
  is_dealer: boolean;
  is_sb: boolean;
  is_bb: boolean;
  is_turn: boolean;
}

export interface PotInfo {
  amount: number;
  eligible: number[];
  label: string;
}

export interface WinnerInfo {
  seat: number;
  name: string;
  amount: number;
  hand_name: string;
  hand_detail: string;
  pot_label: string;
}

export interface GameState {
  mode: GameMode;
  hand_number: number;
  phase: StreetPhase;
  small_blind: number;
  big_blind: number;
  starting_stack: number;
  dealer_idx: number;
  sb_idx: number;
  bb_idx: number;
  current_actor: number | null;
  pot: number;
  current_bet: number;
  board: string[];
  seats: SeatState[];
  legal_actions: LegalActions | null;
  pots: PotInfo[];
  winners: WinnerInfo[];
  won_without_showdown: boolean;
}

export interface HudStat {
  seat_idx: number;
  name: string;
  hands: number;
  vpip: number;
  pfr: number;
  three_bet: number;
  fold_to_bet: number;
  af: number;
  archetype: string;
}

export interface BotThought {
  seat_idx?: number;
  player_name?: string;
  profile?: string;
  hole_cards?: string[];
  street: string;
  hand_category: string;
  equity_pct: number;
  pot_odds_pct: number;
  spr: number;
  board_texture: string[];
  draws: string[];
  mccfr_probs: Record<string, number>;
  final_probs: Record<string, number>;
  exploit_note: string;
  decision_reason: string;
  chosen_action: string;
  chosen_amount: number;
}

export interface ActionEvent {
  seq: number;
  kind: 'new_hand' | 'post_blind' | 'deal_street' | 'action' | 'pot_award' | 'showdown';
  street: string;
  seat: number | null;
  player_name: string | null;
  action: string | null;
  amount: number;
  to_amount: number;
  pot_after: number;
  stack_after: number | null;
  cards: string[];
  board: string[];
  description: string;
  thought?: BotThought;
}

export interface HeroDecisionGrade {
  street: string;
  action: string;
  amount: number;
  equity_pct: number;
  pot_odds_pct: number;
  grade: string;
  note: string;
}

export interface HandAnalysis {
  hand_number: number;
  hero_net: number;
  won_without_showdown: boolean;
  winners: WinnerInfo[];
  hero_decisions: HeroDecisionGrade[];
  bot_thoughts: BotThought[];
}

export interface CoachMetricExplanation {
  value_pct?: number;
  value?: number;
  title: string;
  explanation: string;
}

export interface CoachDecisionStep {
  step: number;
  title: string;
  detail: string;
}

export interface CoachActionReason {
  key: 'raise' | 'call' | 'fold';
  label: string;
  pct: number;
  verdict: string;
  why: string;
  disabled?: boolean;
}

export interface OutsCategory {
  category_id: number;
  name: string;
  count: number;
  cards: string[];
}

export interface OutsAnalysis {
  street: string;
  total_outs: number;
  unseen_cards: number;
  next_card_pct: number;
  by_river_pct: number;
  rule_4_2_note: string;
  categories: OutsCategory[];
  summary_tr: string;
}

export interface SizingOption {
  label: string;
  amount_chips: number;
  ev_chips: number;
  fold_equity_pct: number;
  formula_tr: string;
  when_to_use_tr: string;
}

export interface MathEvBreakdown {
  fold_ev: number | null;
  check_call_label: string;
  check_call_ev: number;
  check_call_formula: string;
  sizing_options: SizingOption[];
  best_math_key: string;
  best_math_label: string;
  sizing_guide_tr: string;
}

export interface BotStrategyFactor {
  key: string;
  title: string;
  badge: string;
  explanation: string;
}

export interface MathVsBotComparison {
  math_pick: string;
  bot_pick: string;
  aligned: boolean;
  explanation_tr: string;
}

export interface CoachAdvice {
  available: boolean;
  message?: string;
  street?: string;
  hand_label?: string;
  hand_tier?: string;
  equity_pct?: number;
  pot_odds_pct?: number;
  spr?: number;
  pot_chips?: number;
  call_chips?: number;
  suggested_bet_chips?: number;
  ev_verdict?: string;
  headline_action?: string;
  confidence_label?: string;
  board_texture?: string[];
  draws?: string[];
  gto_probs?: Record<string, number>;
  gto_mix_note?: string;
  recommended_action?: string;
  tip?: string;
  metrics_explained?: {
    equity: CoachMetricExplanation;
    pot_odds: CoachMetricExplanation;
    spr: CoachMetricExplanation;
  };
  decision_steps?: CoachDecisionStep[];
  action_reasons?: CoachActionReason[];
  outs_analysis?: OutsAnalysis;
  math_ev_breakdown?: MathEvBreakdown;
  bot_strategy_factors?: BotStrategyFactor[];
  math_vs_bot_comparison?: MathVsBotComparison;
}

export interface GameResponse {
  game_id: string;
  state: GameState;
  hud_stats: Record<number, HudStat>;
  events: ActionEvent[];
  hand_analysis: HandAnalysis | null;
}

export interface HistorySummary {
  hand_id: string;
  timestamp: string;
  hand_number: number;
  mode: GameMode;
  blinds: string;
  board: string[];
  pot: number;
  hero_cards: string[];
  hero_net: number;
  winners: WinnerInfo[];
  won_without_showdown: boolean;
}

export interface HistoryDetail {
  hand_id: string;
  timestamp: string;
  hand_number: number;
  mode: GameMode;
  blinds: string;
  dealer_idx: number;
  board: string[];
  total_pot: number;
  pots: PotInfo[];
  winners: WinnerInfo[];
  won_without_showdown: boolean;
  players: {
    seat_idx: number;
    name: string;
    is_human: boolean;
    profile: string;
    position: string;
    hole_cards: string[];
    starting_stack: number;
    ending_stack: number;
    net_delta: number;
  }[];
  events: ActionEvent[];
  coach_analysis: HandAnalysis;
}

export interface TrainingHistoryEntry {
  timestamp: string;
  total_iterations: number;
  infosets: number;
  avg_regret: number;
  strategy_delta: number;
}

export interface MccfrStatus {
  running: boolean;
  done: number;
  target: number;
  infosets: number;
  total_iterations: number;
  avg_regret: number;
  strategy_delta: number;
  has_checkpoint: boolean;
  training_history: TrainingHistoryEntry[];
  cpu_workers: number;
  cpp_available?: boolean;
  algorithm?: string;
  loaded: boolean;
  message: string;
}

export interface BenchmarkMatch {
  opponent_key: string;
  opponent_name: string;
  anchor_elo: number;
  pairs: number;
  hands: number;
  bb_per_100: number;
  ci95_bb_per_100: number;
  mbb_per_hand: number;
  win_prob: number;
  verdict_tr: string;
}

export interface BenchmarkResult {
  run_id: string;
  timestamp: string;
  blueprint_iterations: number;
  infosets: number;
  avg_regret: number;
  pairs_per_opponent: number;
  total_hands: number;
  elo: number;
  tier_tr: string;
  overall_bb_per_100: number;
  overall_mbb_per_hand: number;
  elapsed_seconds: number;
  matches: BenchmarkMatch[];
}

export interface BenchmarkStatus {
  running: boolean;
  message: string;
  latest: BenchmarkResult | null;
  history: BenchmarkResult[];
}

export interface OllamaStatus {
  online: boolean;
  models: string[];
  recommended_model: string;
  url: string;
  error: string | null;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface CoachChatResponse {
  reply: string;
  model: string;
  hand_number: number;
  phase: string;
}

export interface StudySpotSummary {
  id: string;
  category: string;
  category_label: string;
  title: string;
  hero_pos: string;
  villain_pos: string | null;
  action_context: string;
  tip_tr: string;
  can_call: boolean;
  summary: {
    raise_pct: number;
    call_pct: number;
    fold_pct: number;
  };
}

export interface StudyChartData extends StudySpotSummary {
  rank_order: string[];
  chart: Record<string, { raise: number; call: number; fold: number }>;
}

export interface CurriculumModule {
  num: number;
  id: string;
  section: string;
  title: string;
  subtitle: string;
  kind: 'preflop' | 'postflop';
  spot_ids: string[];
  default_hero: string;
  default_villain: string | null;
}

export interface StudyDrillQuestion {
  mode: 'preflop' | 'flop' | 'turn' | 'river';
  spot_id: string;
  module_id?: string;
  module_title?: string;
  pot_type?: string;
  title: string;
  hero_pos: string;
  villain_pos: string | null;
  action_context: string;
  tip_tr?: string;
  can_call: boolean;
  facing_bet?: boolean;
  hand_key?: string;
  hand_detail?: string;
  hero_cards: string[];
  board?: string[];
  pot?: number;
  to_call?: number;
  eff_stack?: number;
  probs: { raise: number; call: number; fold: number };
  best_action: 'raise' | 'call' | 'fold';
  evs?: { fold: number; call: number; raise: number };
  best_raise_to?: number;
  exploitability_pct?: number;
  active_combos?: number;
  elapsed_ms?: number;
  review_mistake_id?: string;
}

export interface SavedMistake {
  id: string;
  source: 'game' | 'drill';
  timestamp: string;
  spot_id: string;
  module_id: string | null;
  title: string;
  mode: 'preflop' | 'flop' | 'turn' | 'river';
  hero_pos: string;
  villain_pos: string | null;
  action_context: string;
  can_call: boolean;
  facing_bet?: boolean;
  hero_cards: string[];
  board: string[];
  hand_key: string | null;
  hand_detail: string | null;
  pot: number | null;
  to_call: number | null;
  user_action: 'raise' | 'call' | 'fold';
  best_action: 'raise' | 'call' | 'fold';
  probs: { raise: number; call: number; fold: number };
  evs?: { fold: number; call: number; raise: number } | null;
  resolved: boolean;
  review_count: number;
}

export interface StudyMistakesResponse {
  stats: {
    total_attempts: number;
    correct_attempts: number;
    accuracy_pct: number;
    unresolved_count: number;
    resolved_count: number;
    game_mistakes_count: number;
    drill_mistakes_count: number;
  };
  top_leaks: {
    key: string;
    label: string;
    spot_id: string | null;
    module_id: string | null;
    source: 'game' | 'drill';
    mistakes: number;
  }[];
  mistakes: SavedMistake[];
}

export interface StudyStreetGrade {
  street: string;
  user_action: 'raise' | 'call' | 'fold';
  best_action: 'raise' | 'call' | 'fold';
  chosen_prob: number;
  best_prob: number;
  probs: { raise: number; call: number; fold: number };
  is_correct: boolean;
  hand_label: string;
  exploitability_badge?: string | null;
  pot: number;
  to_call: number;
}

export interface StudyHandState {
  study_id: string;
  title: string;
  spot_id: string;
  module_id: string | null;
  players_mode: '2way' | '3way';
  hero_pos: string;
  villain_positions: string[];
  phase: string;
  pot: number;
  big_blind: number;
  board: string[];
  hero_cards: string[];
  seats: SeatState[];
  legal_actions: LegalActions | null;
  winners: WinnerInfo[];
  is_finished: boolean;
  street_grades: StudyStreetGrade[];
  suggested_bet: number;
}
