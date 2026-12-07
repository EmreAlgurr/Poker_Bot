import React, { useCallback, useEffect, useState } from 'react';
import { api } from './api/client';
import { GtoLabModal } from './components/GtoLabModal';
import { HandHistoryModal } from './components/HandHistoryModal';
import { LeakFinderModal } from './components/LeakFinderModal';
import { Lobby } from './components/Lobby';
import { PokerTable } from './components/PokerTable';
import type {
  BlueprintInfo,
  BotProfileInfo,
  GameMode,
  GameResponse,
  SixMaxPreset,
} from './types/poker';
import { sound } from './utils/sound';

export function App() {
  const [profiles, setProfiles] = useState<BotProfileInfo[]>([]);
  const [presets, setPresets] = useState<SixMaxPreset[]>([]);
  const [blueprint, setBlueprint] = useState<BlueprintInfo | null>(null);
  const [latestElo, setLatestElo] = useState<number | null>(null);
  const [activeGame, setActiveGame] = useState<GameResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [backendError, setBackendError] = useState('');

  const [fourColor, setFourColor] = useState(true);
  const [soundOn, setSoundOn] = useState(true);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [gtoLabOpen, setGtoLabOpen] = useState(false);
  const [leaksOpen, setLeaksOpen] = useState(false);

  const loadMeta = useCallback(() => {
    api
      .health()
      .then((h) => {
        setBlueprint(h.blueprint);
        setLatestElo(h.latest_elo);
        setBackendError('');
      })
      .catch(() => setBackendError('Backend bağlantısı bekleniyor (Port 8000)...'));

    api
      .profiles()
      .then((res) => {
        setProfiles(res.profiles);
        setPresets(res.six_max_presets);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    loadMeta();
  }, [loadMeta]);

  const handleToggleSound = () => {
    setSoundOn((prev) => {
      const next = !prev;
      sound.enabled = next;
      return next;
    });
  };

  const handleStartGame = async (cfg: {
    mode: GameMode;
    small_blind: number;
    big_blind: number;
    starting_stack: number;
    hero_name: string;
    hu_profile: string;
    six_max_preset: string;
    custom_bots?: { name: string; profile: string }[];
  }) => {
    setLoading(true);
    setBackendError('');
    try {
      const res = await api.newGame(cfg);
      setActiveGame(res);
    } catch (e) {
      setBackendError(e instanceof Error ? e.message : 'Oyun başlatılamadı');
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      {backendError && (
        <div className="bg-amber-500/20 border-b border-amber-500/40 text-amber-200 text-xs text-center py-1.5 px-4">
          {backendError}
        </div>
      )}

      {!activeGame ? (
        <Lobby
          profiles={profiles}
          presets={presets}
          blueprint={blueprint}
          latestElo={latestElo}
          loading={loading}
          onStartGame={handleStartGame}
          onOpenHistory={() => setHistoryOpen(true)}
          onOpenGtoLab={() => setGtoLabOpen(true)}
          onOpenLeaks={() => setLeaksOpen(true)}
        />
      ) : (
        <PokerTable
          key={activeGame.game_id}
          initialData={activeGame}
          fourColor={fourColor}
          soundOn={soundOn}
          onToggleFourColor={() => setFourColor((v) => !v)}
          onToggleSound={handleToggleSound}
          onBackToLobby={() => setActiveGame(null)}
          onOpenHistory={() => setHistoryOpen(true)}
          onOpenGtoLab={() => setGtoLabOpen(true)}
          onOpenLeaks={() => setLeaksOpen(true)}
        />
      )}

      <HandHistoryModal
        open={historyOpen}
        fourColor={fourColor}
        onClose={() => setHistoryOpen(false)}
      />

      <GtoLabModal
        open={gtoLabOpen}
        onClose={() => setGtoLabOpen(false)}
        onBlueprintUpdated={loadMeta}
      />

      <LeakFinderModal
        open={leaksOpen}
        fourColor={fourColor}
        onClose={() => setLeaksOpen(false)}
      />
    </>
  );
}

export default App;
