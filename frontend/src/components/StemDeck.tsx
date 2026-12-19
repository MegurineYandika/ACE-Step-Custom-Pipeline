interface Props {
  audioPath: string;
  onChangePath: (path: string) => void;
  stemUrls: Record<string, string>;
  zipUrl: string | null;
  busy: boolean;
  onSplit: () => void;
}

const STEMS = ['vocals', 'drums', 'bass', 'guitar', 'piano', 'other'] as const;

export function StemDeck({ audioPath, onChangePath, stemUrls, zipUrl, busy, onSplit }: Props) {
  return (
    <div className="section-card">
      <div className="section-title">6-Stem Separation Deck (htdemucs_6s • Ephemeral CUDA)</div>
      <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 8 }}>
        <input
          type="text"
          value={audioPath}
          onChange={(e) => onChangePath(e.target.value)}
          placeholder="Relative path in workspace, e.g. outputs/web/track.wav"
        />
        <button className="primary" style={{ width: 'auto', whiteSpace: 'nowrap' }} disabled={busy || !audioPath.trim()} onClick={onSplit}>
          {busy ? 'Splitting...' : 'Split into 6 Stems'}
        </button>
      </div>
      {zipUrl && (
        <div style={{ marginBottom: 8 }}>
          <a href={zipUrl} download>
            <button type="button">Download All 6 Stems (.zip)</button>
          </a>
        </div>
      )}
      <div className="stem-grid">
        {STEMS.map((name) => (
          <div key={name} className="kpi-card">
            <div className="kpi-label" style={{ textTransform: 'capitalize', fontWeight: 700 }}>{name}</div>
            {stemUrls[name] ? (
              <audio controls preload="none" src={stemUrls[name]} />
            ) : (
              <div style={{ color: 'var(--muted)', marginTop: 6 }}>Not split yet.</div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
