import React, { useState } from 'react';
import { Cpu, Flame, Shield, Sparkles, Trophy, Users } from 'lucide-react';
import type { BlueprintInfo, BotProfileInfo, GameMode, SixMaxPreset } from '../types/poker';

interface LobbyProps {
  profiles: BotProfileInfo[];
  presets: SixMaxPreset[];
  blueprint: BlueprintInfo | null;
  latestElo: number | null;
  loading: boolean;
  onStartGame: (cfg: {
    mode: GameMode;
    small_blind: number;
    big_blind: number;
    starting_stack: number;
    hero_name: string;
    hu_profile: string;
    six_max_preset: string;
    custom_bots?: { name: string; profile: string }[];
  }) => void;
  onOpenHistory: () => void;
  onOpenGtoLab: () => void;
}

const STAKES_OPTIONS = [
  { label: '5 / 10 (100 BB — 1,000 Çip)', sb: 5, bb: 10, stack: 1000 },
  { label: '10 / 20 (100 BB — 2,000 Çip)', sb: 10, bb: 20, stack: 2000 },
  { label: '5 / 10 Deep (200 BB — 2,000 Çip)', sb: 5, bb: 10, stack: 2000 },
];

export const Lobby: React.FC<LobbyProps> = ({
  profiles,
  presets,
  blueprint,
  latestElo,
  loading,
  onStartGame,
  onOpenHistory,
  onOpenGtoLab,
}) => {
  const [mode, setMode] = useState<GameMode>('heads_up');
  const [heroName, setHeroName] = useState('Sen');
  const [huProfile, setHuProfile] = useState('gto_pro');
  const [sixPreset, setSixPreset] = useState('mixed');
  const [customMode, setCustomMode] = useState(false);
  const [customBots, setCustomBots] = useState<{ name: string; profile: string }[]>([
    { name: 'Atlas', profile: 'gto_pro' },
    { name: 'Kuzey', profile: 'tag' },
    { name: 'Viper', profile: 'lag' },
    { name: 'Kaya', profile: 'calling_station' },
    { name: 'Orion', profile: 'gto_pro' },
  ]);
  const [stakeIdx, setStakeIdx] = useState(0);

  const selectedStake = STAKES_OPTIONS[stakeIdx];

  const handleStart = () => {
    onStartGame({
      mode,
      small_blind: selectedStake.sb,
      big_blind: selectedStake.bb,
      starting_stack: selectedStake.stack,
      hero_name: heroName.trim() || 'Sen',
      hu_profile: huProfile,
      six_max_preset: sixPreset,
      custom_bots: mode === 'six_max' && customMode ? customBots : undefined,
    });
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col items-center justify-center p-4 md:p-8 relative overflow-hidden">
      {/* Subtle casino glow */}
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(ellipse_at_top,_rgba(16,185,129,0.14),_transparent_60%)]" />

      <div className="relative z-10 w-full max-w-5xl flex flex-col gap-6">
        {/* Header */}
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div>
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 text-xs font-semibold mb-2">
              <Sparkles className="w-3.5 h-3.5" />
              MCCFR+ GTO Blueprint + Hibrit Range Equity
            </div>
            <h1 className="text-3xl md:text-4xl font-black tracking-tight text-white">
              NeonHoldem <span className="text-emerald-400">AI</span>
            </h1>
            <p className="text-slate-400 text-sm mt-1">
              No-Limit Texas Hold&apos;em — 1v1 Heads-Up veya 6-Max masada yapay zekâ botlarına karşı oyna ve analiz et.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={onOpenGtoLab}
              className="px-3.5 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-semibold text-emerald-300 flex items-center gap-2 transition cursor-pointer"
            >
              <Cpu className="w-4 h-4" />
              {blueprint?.loaded
                ? `MCCFR: ${blueprint.total_iterations.toLocaleString('tr-TR')} el${
                    latestElo ? ` · Elo ${latestElo}` : ''
                  }`
                : 'GTO Lab (MCCFR)'}
            </button>
            <button
              type="button"
              onClick={onOpenHistory}
              className="px-3.5 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-semibold text-slate-200 flex items-center gap-2 transition cursor-pointer"
            >
              <Trophy className="w-4 h-4 text-amber-400" />
              El Geçmişi
            </button>
          </div>
        </div>

        {/* Main Config Card */}
        <div className="bg-slate-900/80 border border-slate-800 rounded-3xl p-6 shadow-2xl backdrop-blur-md flex flex-col gap-6">
          {/* Step 1: Mode Selection */}
          <div>
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">
              1. Masa Formatı Seçin
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
              <button
                type="button"
                onClick={() => setMode('heads_up')}
                className={`p-4 rounded-2xl border text-left transition cursor-pointer ${
                  mode === 'heads_up'
                    ? 'bg-emerald-500/10 border-emerald-400 shadow-lg shadow-emerald-500/10'
                    : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-bold text-base text-white flex items-center gap-2">
                    <Shield className="w-4 h-4 text-emerald-400" />
                    1v1 Heads-Up
                  </span>
                  <span className="text-[11px] px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 font-semibold">
                    En Derin Strateji
                  </span>
                </div>
                <p className="text-xs text-slate-400 mt-1.5">
                  Teke tek düello. MCCFR+ GTO blueprint&apos;inin en yüksek doğrulukla çalıştığı saf strateji formatı.
                </p>
              </button>

              <button
                type="button"
                onClick={() => setMode('six_max')}
                className={`p-4 rounded-2xl border text-left transition cursor-pointer ${
                  mode === 'six_max'
                    ? 'bg-emerald-500/10 border-emerald-400 shadow-lg shadow-emerald-500/10'
                    : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-bold text-base text-white flex items-center gap-2">
                    <Users className="w-4 h-4 text-sky-400" />
                    6-Max Masa
                  </span>
                  <span className="text-[11px] px-2 py-0.5 rounded-full bg-sky-500/20 text-sky-300 font-semibold">
                    6 Oyuncu
                  </span>
                </div>
                <p className="text-xs text-slate-400 mt-1.5">
                  5 farklı karakterdeki yapay zekâ botuna karşı tam pozisyon oyunu, çoklu potlar ve yan potlar.
                </p>
              </button>
            </div>
          </div>

          {/* Step 2: Opponent Selection */}
          <div>
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">
              2. Rakip Profili {mode === 'six_max' ? '/ Masa Kadrosu' : ''}
            </h2>

            {mode === 'heads_up' ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                {profiles.map((p) => (
                  <button
                    key={p.key}
                    type="button"
                    onClick={() => setHuProfile(p.key)}
                    className={`p-3.5 rounded-2xl border text-left transition cursor-pointer ${
                      huProfile === p.key
                        ? 'bg-slate-800/90 border-emerald-400 ring-1 ring-emerald-400/50'
                        : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-bold text-sm text-white">{p.name_tr}</span>
                      <span className="text-[10px] font-bold px-1.5 py-0.5 rounded bg-slate-800 text-emerald-300 border border-slate-700">
                        {p.badge}
                      </span>
                    </div>
                    <div className="text-[11px] text-emerald-400/90 font-medium mt-0.5">{p.subtitle_tr}</div>
                    <p className="text-[11px] text-slate-400 mt-1.5 leading-relaxed">{p.description_tr}</p>
                  </button>
                ))}
              </div>
            ) : (
              <div className="flex flex-col gap-3">
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  {presets.map((pr) => (
                    <button
                      key={pr.key}
                      type="button"
                      onClick={() => {
                        setSixPreset(pr.key);
                        setCustomMode(false);
                      }}
                      className={`p-3.5 rounded-2xl border text-left transition cursor-pointer ${
                        !customMode && sixPreset === pr.key
                          ? 'bg-slate-800/90 border-emerald-400'
                          : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
                      }`}
                    >
                      <div className="font-bold text-sm text-white">{pr.name_tr}</div>
                      <p className="text-[11px] text-slate-400 mt-1">{pr.description_tr}</p>
                    </button>
                  ))}
                </div>

                <div className="flex items-center justify-between">
                  <button
                    type="button"
                    onClick={() => setCustomMode((v) => !v)}
                    className="text-xs text-emerald-400 hover:text-emerald-300 font-semibold cursor-pointer"
                  >
                    {customMode ? 'Hazır Kadroya Dön' : 'Koltukları Tek Tek Özelleştir →'}
                  </button>
                </div>

                {customMode && (
                  <div className="grid grid-cols-1 sm:grid-cols-5 gap-2.5 bg-slate-950/70 p-3 rounded-2xl border border-slate-800">
                    {customBots.map((bot, idx) => (
                      <div key={idx} className="flex flex-col gap-1.5">
                        <span className="text-[10px] text-slate-400 font-semibold">Koltuk {idx + 2}</span>
                        <input
                          type="text"
                          value={bot.name}
                          onChange={(e) => {
                            const copy = [...customBots];
                            copy[idx] = { ...copy[idx], name: e.target.value };
                            setCustomBots(copy);
                          }}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2 py-1 text-xs text-white"
                        />
                        <select
                          value={bot.profile}
                          onChange={(e) => {
                            const copy = [...customBots];
                            copy[idx] = { ...copy[idx], profile: e.target.value };
                            setCustomBots(copy);
                          }}
                          className="bg-slate-900 border border-slate-700 rounded-lg px-2 py-1 text-xs text-emerald-300"
                        >
                          {profiles.map((p) => (
                            <option key={p.key} value={p.key}>
                              {p.name_tr}
                            </option>
                          ))}
                        </select>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Step 3: Name & Stakes */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 items-end">
            <div>
              <label className="block text-xs font-bold uppercase tracking-wider text-slate-400 mb-2">
                Oyuncu Adınız
              </label>
              <input
                type="text"
                value={heroName}
                maxLength={18}
                onChange={(e) => setHeroName(e.target.value)}
                className="w-full bg-slate-950 border border-slate-700 rounded-xl px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-emerald-400"
              />
            </div>

            <div>
              <label className="block text-xs font-bold uppercase tracking-wider text-slate-400 mb-2">
                Blind & Başlangıç Çipi
              </label>
              <select
                value={stakeIdx}
                onChange={(e) => setStakeIdx(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-700 rounded-xl px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-emerald-400"
              >
                {STAKES_OPTIONS.map((opt, idx) => (
                  <option key={idx} value={idx}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <button
            type="button"
            disabled={loading}
            onClick={handleStart}
            className="w-full py-3.5 rounded-2xl bg-gradient-to-r from-emerald-500 to-teal-400 hover:from-emerald-400 hover:to-teal-300 text-slate-950 font-black text-base tracking-wide shadow-xl shadow-emerald-500/20 flex items-center justify-center gap-2 transition cursor-pointer disabled:opacity-50"
          >
            <Flame className="w-5 h-5" />
            {loading ? 'Masa Hazırlanıyor...' : 'Masaya Otur ve Oyna'}
          </button>
        </div>
      </div>
    </div>
  );
};
