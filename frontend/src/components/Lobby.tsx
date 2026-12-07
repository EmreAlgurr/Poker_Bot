import React, { useState } from 'react';
import { Cpu, History, Play, Shield, ShieldAlert, Users } from 'lucide-react';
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
  onOpenLeaks: () => void;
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
  onOpenLeaks,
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
    <div className="min-h-screen bg-[#0c0e12] text-zinc-100 flex flex-col items-center justify-center p-4 md:p-8">
      <div className="w-full max-w-4xl flex flex-col gap-6">
        {/* Clean Header */}
        <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4">
          <div>
            <div className="text-[11px] font-medium uppercase tracking-widest text-zinc-500 mb-1">
              C++20 DCFR Solver &amp; GTO Coach
            </div>
            <h1 className="text-2xl md:text-3xl font-bold tracking-tight text-zinc-100">
              HoldemGTO
            </h1>
            <p className="text-zinc-400 text-sm mt-1">
              No-Limit Texas Hold&apos;em — 1v1 Heads-Up veya 6-Max masada oyna, canlı koçla çalış.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onOpenLeaks}
              className="px-3.5 py-2 rounded-lg bg-[#14161a] hover:bg-zinc-800 border border-zinc-800 text-xs font-medium text-zinc-200 flex items-center gap-2 transition cursor-pointer"
            >
              <ShieldAlert className="w-3.5 h-3.5 text-rose-400" />
              Leak Finder
            </button>
            <button
              type="button"
              onClick={onOpenGtoLab}
              className="px-3.5 py-2 rounded-lg bg-[#14161a] hover:bg-zinc-800 border border-zinc-800 text-xs font-medium text-zinc-200 flex items-center gap-2 transition cursor-pointer"
            >
              <Cpu className="w-3.5 h-3.5 text-zinc-400" />
              {blueprint?.loaded
                ? `${blueprint.total_iterations.toLocaleString('tr-TR')} el${
                    latestElo ? ` · Elo ${latestElo}` : ''
                  }`
                : 'GTO Lab'}
            </button>
            <button
              type="button"
              onClick={onOpenHistory}
              className="px-3.5 py-2 rounded-lg bg-[#14161a] hover:bg-zinc-800 border border-zinc-800 text-xs font-medium text-zinc-200 flex items-center gap-2 transition cursor-pointer"
            >
              <History className="w-3.5 h-3.5 text-zinc-400" />
              El Geçmişi
            </button>
          </div>
        </div>

        {/* Main Config Card */}
        <div className="bg-[#14161a] border border-zinc-800 rounded-2xl p-6 flex flex-col gap-6">
          {/* Step 1: Mode Selection */}
          <div>
            <h2 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400 mb-3">
              1. Masa Formatı
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <button
                type="button"
                onClick={() => setMode('heads_up')}
                className={`p-4 rounded-xl border text-left transition cursor-pointer ${
                  mode === 'heads_up'
                    ? 'bg-[#1a1d24] border-zinc-300'
                    : 'bg-[#101216] border-zinc-800 hover:border-zinc-700'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-sm text-zinc-100 flex items-center gap-2">
                    <Shield className="w-4 h-4 text-zinc-300" />
                    1v1 Heads-Up
                  </span>
                  <span className="text-[10px] px-2 py-0.5 rounded-md bg-zinc-800 text-zinc-300 font-medium">
                    Canlı DCFR Solver
                  </span>
                </div>
                <p className="text-xs text-zinc-400 mt-1.5 leading-relaxed">
                  Teke tek düello. C++20 Turn/River DCFR çözücüsünün tam doğrulukla çalıştığı format.
                </p>
              </button>

              <button
                type="button"
                onClick={() => setMode('six_max')}
                className={`p-4 rounded-xl border text-left transition cursor-pointer ${
                  mode === 'six_max'
                    ? 'bg-[#1a1d24] border-zinc-300'
                    : 'bg-[#101216] border-zinc-800 hover:border-zinc-700'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-sm text-zinc-100 flex items-center gap-2">
                    <Users className="w-4 h-4 text-zinc-300" />
                    6-Max Masa
                  </span>
                  <span className="text-[10px] px-2 py-0.5 rounded-md bg-zinc-800 text-zinc-300 font-medium">
                    6 Oyuncu
                  </span>
                </div>
                <p className="text-xs text-zinc-400 mt-1.5 leading-relaxed">
                  5 farklı stildeki bota karşı tam pozisyon oyunu, çoklu potlar ve yan potlar.
                </p>
              </button>
            </div>
          </div>

          {/* Step 2: Opponent Selection */}
          <div>
            <h2 className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400 mb-3">
              2. Rakip Profili {mode === 'six_max' ? '/ Masa Kadrosu' : ''}
            </h2>

            {mode === 'heads_up' ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                {profiles.map((p) => (
                  <button
                    key={p.key}
                    type="button"
                    onClick={() => setHuProfile(p.key)}
                    className={`p-3.5 rounded-xl border text-left transition cursor-pointer ${
                      huProfile === p.key
                        ? 'bg-[#1a1d24] border-zinc-300'
                        : 'bg-[#101216] border-zinc-800 hover:border-zinc-700'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-sm text-zinc-100">{p.name_tr}</span>
                      <span className="text-[10px] font-medium px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-300">
                        {p.badge}
                      </span>
                    </div>
                    <div className="text-[11px] text-zinc-400 font-medium mt-0.5">{p.subtitle_tr}</div>
                    <p className="text-[11px] text-zinc-500 mt-1.5 leading-relaxed">{p.description_tr}</p>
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
                      className={`p-3.5 rounded-xl border text-left transition cursor-pointer ${
                        !customMode && sixPreset === pr.key
                          ? 'bg-[#1a1d24] border-zinc-300'
                          : 'bg-[#101216] border-zinc-800 hover:border-zinc-700'
                      }`}
                    >
                      <div className="font-semibold text-sm text-zinc-100">{pr.name_tr}</div>
                      <p className="text-[11px] text-zinc-400 mt-1">{pr.description_tr}</p>
                    </button>
                  ))}
                </div>

                <div className="flex items-center justify-between">
                  <button
                    type="button"
                    onClick={() => setCustomMode((v) => !v)}
                    className="text-xs text-zinc-300 hover:text-white font-medium cursor-pointer"
                  >
                    {customMode ? 'Hazır Kadroya Dön' : 'Koltukları Tek Tek Özelleştir →'}
                  </button>
                </div>

                {customMode && (
                  <div className="grid grid-cols-1 sm:grid-cols-5 gap-2.5 bg-[#101216] p-3 rounded-xl border border-zinc-800">
                    {customBots.map((bot, idx) => (
                      <div key={idx} className="flex flex-col gap-1.5">
                        <span className="text-[10px] text-zinc-500 font-medium">Koltuk {idx + 2}</span>
                        <input
                          type="text"
                          value={bot.name}
                          onChange={(e) => {
                            const copy = [...customBots];
                            copy[idx] = { ...copy[idx], name: e.target.value };
                            setCustomBots(copy);
                          }}
                          className="bg-[#14161a] border border-zinc-700 rounded-md px-2 py-1 text-xs text-zinc-100"
                        />
                        <select
                          value={bot.profile}
                          onChange={(e) => {
                            const copy = [...customBots];
                            copy[idx] = { ...copy[idx], profile: e.target.value };
                            setCustomBots(copy);
                          }}
                          className="bg-[#14161a] border border-zinc-700 rounded-md px-2 py-1 text-xs text-zinc-200"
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
              <label className="block text-[11px] font-semibold uppercase tracking-wider text-zinc-400 mb-2">
                Oyuncu Adı
              </label>
              <input
                type="text"
                value={heroName}
                maxLength={18}
                onChange={(e) => setHeroName(e.target.value)}
                className="w-full bg-[#101216] border border-zinc-800 rounded-lg px-3.5 py-2.5 text-sm text-zinc-100 focus:outline-none focus:border-zinc-500"
              />
            </div>

            <div>
              <label className="block text-[11px] font-semibold uppercase tracking-wider text-zinc-400 mb-2">
                Blind &amp; Başlangıç Çipi
              </label>
              <select
                value={stakeIdx}
                onChange={(e) => setStakeIdx(Number(e.target.value))}
                className="w-full bg-[#101216] border border-zinc-800 rounded-lg px-3.5 py-2.5 text-sm text-zinc-100 focus:outline-none focus:border-zinc-500"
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
            className="w-full py-3 rounded-xl bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-sm flex items-center justify-center gap-2 transition cursor-pointer disabled:opacity-50"
          >
            <Play className="w-4 h-4 fill-current" />
            {loading ? 'Masa Hazırlanıyor...' : 'Masaya Otur ve Oyna'}
          </button>
        </div>
      </div>
    </div>
  );
};
