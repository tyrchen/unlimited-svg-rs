import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Code2,
  Columns2,
  Copy,
  Cpu,
  Download,
  Eye,
  History,
  Image as ImageIcon,
  Loader2,
  Moon,
  Sparkles,
  Square,
  Sun,
  Trash2,
  Upload,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';

interface HealthInfo {
  status: string;
  device_name: string;
  precision: string;
  aot_metallib_kb: number;
  residency_mib: number;
  kv_cache_mib: number;
  load_ms: number;
}

interface SvgStats {
  bytes: number;
  total_elements: number;
  tag_counts: Record<string, number>;
  view_box?: string | null;
  width?: string | null;
  height?: string | null;
}

interface TraceMetrics {
  preprocess_ms: number;
  vision_ms: number;
  prefill_ms: number;
  decode_ms: number;
  total_ms: number;
  output_tokens: number;
  decode_tokens_per_sec: number;
  precision: string;
}

interface TraceResult {
  svg: string | null;
  raw_text: string;
  stats: SvgStats | null;
  input_dimensions: [number, number];
  metrics: TraceMetrics;
}

interface HistorySummary {
  id: string;
  filename: string;
  width: number;
  height: number;
  output_tokens: number;
  decode_tps: number;
  svg_bytes: number;
  created_at: string;
}

interface HistoryDetail extends HistorySummary {
  source_data_url: string;
  svg: string;
  raw_text: string;
  stats: SvgStats | null;
  metrics: TraceMetrics | null;
}

type ViewMode = 'split' | 'vector' | 'code';
type CanvasBg = 'checker' | 'light' | 'dark';

interface PresetSample {
  id: string;
  label: string;
  tag: string;
  filename: string;
  url: string;
}

const PRESET_SAMPLES: PresetSample[] = [
  {
    id: 'prism-icon',
    label: 'Prism Icon',
    tag: 'App Icon',
    filename: 'prism-icon.jpg',
    url: '/samples/prism-icon.jpg',
  },
  {
    id: 'alpine-sunset',
    label: 'Alpine Sunset',
    tag: 'Illustration',
    filename: 'alpine-sunset.jpg',
    url: '/samples/alpine-sunset.jpg',
  },
  {
    id: 'neural-chip',
    label: 'Neural Chip',
    tag: 'Isometric',
    filename: 'neural-chip.jpg',
    url: '/samples/neural-chip.jpg',
  },
  {
    id: 'bauhaus-poster',
    label: 'Bauhaus Arch',
    tag: 'Geometric',
    filename: 'bauhaus-poster.png',
    url: '/samples/bauhaus-poster.png',
  },
];

/** Attempts to produce a renderable SVG string even mid-stream before `</svg>` arrives. */
function makeProgressiveSvg(raw: string): string | null {
  const start = raw.indexOf('<svg');
  if (start === -1) return null;
  const slice = raw.slice(start);
  const closeIdx = slice.indexOf('</svg>');
  if (closeIdx !== -1) {
    return slice.slice(0, closeIdx + 6);
  }
  // Trim any incomplete trailing tag so the browser can render completed shapes live.
  const lastGt = slice.lastIndexOf('>');
  if (lastGt === -1) return null;
  let partial = slice.slice(0, lastGt + 1);
  // Balance open <g> / <defs> blocks naively for progressive preview.
  const openDefs = (partial.match(/<defs\b[^>]*>/g) ?? []).length;
  const closeDefs = (partial.match(/<\/defs>/g) ?? []).length;
  if (openDefs > closeDefs) partial += '</defs>';
  const openG = (partial.match(/<g\b[^>]*>/g) ?? []).length;
  const closeG = (partial.match(/<\/g>/g) ?? []).length;
  for (let i = 0; i < Math.max(0, openG - closeG); i++) {
    partial += '</g>';
  }
  return `${partial}</svg>`;
}

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

export default function App() {
  const [dark, setDark] = useState(false);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [history, setHistory] = useState<HistorySummary[]>([]);

  const [sourceUrl, setSourceUrl] = useState<string | null>(null);
  const [sourceName, setSourceName] = useState<string>('untitled.png');
  const [sourceBase64, setSourceBase64] = useState<string | null>(null);

  const [temperature, setTemperature] = useState<number>(0.0);
  const [maxTokens, setMaxTokens] = useState<number>(8192);
  const [stopOnClose, setStopOnClose] = useState<boolean>(true);

  const [viewMode, setViewMode] = useState<ViewMode>('split');
  const [canvasBg, setCanvasBg] = useState<CanvasBg>('checker');
  const [splitPos, setSplitPos] = useState<number>(50);
  const [zoom, setZoom] = useState<number>(100);

  const [running, setRunning] = useState<boolean>(false);
  const [stageText, setStageText] = useState<string>('Idle');
  const [rawText, setRawText] = useState<string>('');
  const [liveTokens, setLiveTokens] = useState<number>(0);
  const [liveTps, setLiveTps] = useState<number>(0);
  const [result, setResult] = useState<TraceResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copied, setCopied] = useState<boolean>(false);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const abortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
  }, [dark]);

  const loadHistory = useCallback(async () => {
    try {
      const resp = await fetch('/v1/history');
      if (resp.ok) {
        setHistory(await resp.json());
      }
    } catch {
      // ignore offline
    }
  }, []);

  useEffect(() => {
    fetch('/health')
      .then((r) => (r.ok ? r.json() : null))
      .then((h) => h && setHealth(h))
      .catch(() => {});
    void loadHistory();
  }, [loadHistory]);

  const acceptFile = useCallback(async (file: File) => {
    if (!file.type.startsWith('image/')) {
      setErrorMsg('Please select a PNG, JPEG, WebP, or BMP image.');
      return;
    }
    setErrorMsg(null);
    const dataUrl = await fileToDataUrl(file);
    const comma = dataUrl.indexOf(',');
    setSourceUrl(dataUrl);
    setSourceName(file.name || 'pasted.png');
    setSourceBase64(comma !== -1 ? dataUrl.slice(comma + 1) : dataUrl);
    setResult(null);
    setRawText('');
    setLiveTokens(0);
    setLiveTps(0);
    setStageText('Ready to trace');
  }, []);

  const loadSample = useCallback(async (sample: PresetSample) => {
    try {
      setErrorMsg(null);
      const resp = await fetch(sample.url);
      if (!resp.ok) {
        throw new Error(`Failed to load sample (${resp.status})`);
      }
      const blob = await resp.blob();
      const file = new File([blob], sample.filename, { type: blob.type || 'image/png' });
      await acceptFile(file);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, [acceptFile]);

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const f = item.getAsFile();
          if (f) {
            void acceptFile(f);
            break;
          }
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [acceptFile]);

  const startTrace = useCallback(async () => {
    if (!sourceBase64 || running) return;
    setRunning(true);
    setErrorMsg(null);
    setResult(null);
    setRawText('');
    setLiveTokens(0);
    setLiveTps(0);
    setStageText('Encoding image on Apple Metal 4…');

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    try {
      const resp = await fetch('/v1/trace/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: ctrl.signal,
        body: JSON.stringify({
          image_base64: sourceBase64,
          filename: sourceName,
          options: {
            temperature,
            max_new_tokens: maxTokens,
            top_p: 0.95,
            stop_on_svg_close: stopOnClose,
          },
        }),
      });

      if (!resp.ok || !resp.body) {
        const text = await resp.text();
        throw new Error(text || `HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });

        let sep = buf.indexOf('\n\n');
        while (sep !== -1) {
          const frame = buf.slice(0, sep);
          buf = buf.slice(sep + 2);
          for (const line of frame.split('\n')) {
            if (!line.startsWith('data:')) continue;
            const payload = line.slice(5).trim();
            if (!payload) continue;
            const evt = JSON.parse(payload);
            if (evt.type === 'vision_complete') {
              setStageText(
                `Decoding SVG (vision ${evt.vision_ms.toFixed(0)} ms · prefill ${evt.prefill_ms.toFixed(0)} ms)`
              );
            } else if (evt.type === 'token') {
              setRawText((prev) => prev + evt.text);
              setLiveTokens(evt.tokens_generated);
              setLiveTps(evt.tokens_per_sec);
            } else if (evt.type === 'done') {
              setResult(evt.result);
              setRawText(evt.result.raw_text);
              setLiveTokens(evt.result.metrics.output_tokens);
              setLiveTps(evt.result.metrics.decode_tokens_per_sec);
              setStageText('Completed');
              void loadHistory();
            } else if (evt.type === 'error') {
              throw new Error(evt.message || 'Tracing failed');
            }
          }
          sep = buf.indexOf('\n\n');
        }
      }
    } catch (err) {
      if ((err as Error).name === 'AbortError') {
        setStageText('Cancelled');
      } else {
        setErrorMsg((err as Error).message || String(err));
        setStageText('Error');
      }
    } finally {
      setRunning(false);
      abortRef.current = null;
    }
  }, [sourceBase64, sourceName, temperature, maxTokens, stopOnClose, running, loadHistory]);

  const cancelTrace = () => {
    abortRef.current?.abort();
  };

  const openHistoryItem = async (id: string) => {
    const resp = await fetch(`/v1/history/${id}`);
    if (!resp.ok) return;
    const item: HistoryDetail = await resp.json();
    setSourceUrl(item.source_data_url);
    setSourceName(item.filename);
    const comma = item.source_data_url.indexOf(',');
    setSourceBase64(comma !== -1 ? item.source_data_url.slice(comma + 1) : null);
    setRawText(item.raw_text || item.svg);
    setResult({
      svg: item.svg,
      raw_text: item.raw_text || item.svg,
      stats: item.stats,
      input_dimensions: [item.width, item.height],
      metrics: item.metrics ?? {
        preprocess_ms: 0,
        vision_ms: 0,
        prefill_ms: 0,
        decode_ms: 0,
        total_ms: 0,
        output_tokens: item.output_tokens,
        decode_tokens_per_sec: item.decode_tps,
        precision: health?.precision ?? 'bf16',
      },
    });
    setLiveTokens(item.output_tokens);
    setLiveTps(item.decode_tps);
    setStageText('Loaded from history');
  };

  const deleteHistoryItem = async (e: React.MouseEvent, id: string) => {
    e.stopPropagation();
    await fetch(`/v1/history/${id}`, { method: 'DELETE' });
    void loadHistory();
  };

  const previewSvg = useMemo(
    () => result?.svg ?? makeProgressiveSvg(rawText),
    [result, rawText]
  );

  const svgDataUrl = useMemo(() => {
    if (!previewSvg) return null;
    return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(previewSvg)}`;
  }, [previewSvg]);

  const copySvg = async () => {
    const content = result?.svg ?? previewSvg;
    if (!content) return;
    await navigator.clipboard.writeText(content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  const downloadSvg = () => {
    const content = result?.svg ?? previewSvg;
    if (!content) return;
    const blob = new Blob([content], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${sourceName.replace(/\.[^.]+$/, '')}.svg`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const bgClass =
    canvasBg === 'checker'
      ? 'checkerboard'
      : canvasBg === 'light'
        ? 'bg-white'
        : 'bg-[#111110]';

  return (
    <div className="flex h-screen flex-col overflow-hidden">
      {/* Top Bar */}
      <header
        className="flex h-13 shrink-0 items-center justify-between border-b px-4"
        style={{ borderColor: 'var(--border)', background: 'var(--surface)' }}
      >
        <div className="flex items-center gap-3">
          <div
            className="flex h-8 w-8 items-center justify-center rounded-lg text-white font-bold text-sm"
            style={{ background: 'var(--accent)' }}
          >
            <Sparkles className="h-4 w-4" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold tracking-tight">Unlimited-SVG Studio</h1>
              <span
                className="rounded-full px-2 py-0.5 text-[11px] font-medium"
                style={{ background: 'var(--surface-muted)', color: 'var(--fg-muted)' }}
              >
                Native Metal 4 AOT
              </span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-3 text-xs" style={{ color: 'var(--fg-muted)' }}>
          {health && (
            <div className="hidden md:flex items-center gap-2 rounded-full border px-3 py-1" style={{ borderColor: 'var(--border)' }}>
              <Cpu className="h-3.5 w-3.5" style={{ color: 'var(--accent)' }} />
              <span>{health.device_name}</span>
              <span>·</span>
              <span className="uppercase font-medium">{health.precision}</span>
              <span>·</span>
              <span>{(health.residency_mib / 1024).toFixed(2)} GiB</span>
            </div>
          )}
          <button
            onClick={() => setDark((d) => !d)}
            className="rounded-lg border p-1.5 hover:opacity-80 cursor-pointer"
            style={{ borderColor: 'var(--border)' }}
            title="Toggle theme"
          >
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </header>

      {/* Body */}
      <div className="flex min-h-0 flex-1">
        {/* Left Sidebar */}
        <aside
          className="flex w-80 shrink-0 flex-col border-r overflow-y-auto"
          style={{ borderColor: 'var(--border)', background: 'var(--surface)' }}
        >
          <div className="p-4 space-y-4">
            {/* Dropzone */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                const f = e.dataTransfer.files?.[0];
                if (f) void acceptFile(f);
              }}
              onClick={() => fileInputRef.current?.click()}
              className="group relative flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-4 text-center cursor-pointer transition-colors"
              style={{
                borderColor: isDragging ? 'var(--accent)' : 'var(--border)',
                background: 'var(--surface-muted)',
              }}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void acceptFile(f);
                }}
              />
              {sourceUrl ? (
                <div className="w-full space-y-2">
                  <img
                    src={sourceUrl}
                    alt={sourceName}
                    className="mx-auto max-h-36 rounded-lg object-contain shadow-sm"
                  />
                  <div className="truncate text-xs font-medium">{sourceName}</div>
                </div>
              ) : (
                <div className="py-4 space-y-1.5">
                  <Upload className="mx-auto h-6 w-6 opacity-60" />
                  <p className="text-xs font-medium">Drop, browse, or paste an image</p>
                  <p className="text-[11px]" style={{ color: 'var(--fg-muted)' }}>
                    PNG · JPEG · WebP · BMP
                  </p>
                </div>
              )}
            </div>

            {/* Preset Samples */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[11px] font-medium" style={{ color: 'var(--fg-muted)' }}>
                <span>Preset Samples</span>
                <span className="text-[10px]">Click to load</span>
              </div>
              <div className="grid grid-cols-4 gap-1.5">
                {PRESET_SAMPLES.map((s) => {
                  const active = sourceName === s.filename;
                  return (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => void loadSample(s)}
                      disabled={running}
                      title={`${s.label} (${s.tag})`}
                      className="group relative overflow-hidden rounded-lg border p-0.5 transition-all disabled:opacity-50 cursor-pointer"
                      style={{
                        borderColor: active ? 'var(--accent)' : 'var(--border)',
                        background: 'var(--surface-muted)',
                      }}
                    >
                      <img
                        src={s.url}
                        alt={s.label}
                        className="aspect-square w-full rounded-md object-cover transition-transform group-hover:scale-105"
                      />
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Parameters */}
            <div className="space-y-3 rounded-xl border p-3 text-xs" style={{ borderColor: 'var(--border)' }}>
              <div>
                <div className="mb-1 flex justify-between">
                  <span className="font-medium">Temperature</span>
                  <span className="font-mono">{temperature.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={temperature}
                  onChange={(e) => setTemperature(parseFloat(e.target.value))}
                  className="w-full accent-[#d97757]"
                />
                <div className="mt-1.5 flex gap-1">
                  {[
                    { label: 'Diagram (0.0)', val: 0.0 },
                    { label: 'Balanced (0.2)', val: 0.2 },
                    { label: 'Scene (0.6)', val: 0.6 },
                  ].map((p) => (
                    <button
                      key={p.label}
                      onClick={() => setTemperature(p.val)}
                      className="flex-1 rounded-md px-1.5 py-1 text-[10px] border cursor-pointer"
                      style={{
                        borderColor: temperature === p.val ? 'var(--accent)' : 'var(--border)',
                        color: temperature === p.val ? 'var(--accent)' : 'var(--fg-muted)',
                      }}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="mb-1 flex justify-between">
                  <span className="font-medium">Max Tokens</span>
                  <span className="font-mono">{maxTokens}</span>
                </div>
                <input
                  type="range"
                  min={1024}
                  max={16384}
                  step={1024}
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(parseInt(e.target.value, 10))}
                  className="w-full accent-[#d97757]"
                />
              </div>

              <label className="flex items-center justify-between cursor-pointer">
                <span className="font-medium">Early stop on &lt;/svg&gt;</span>
                <input
                  type="checkbox"
                  checked={stopOnClose}
                  onChange={(e) => setStopOnClose(e.target.checked)}
                  className="accent-[#d97757]"
                />
              </label>
            </div>

            {/* Action Button */}
            {running ? (
              <button
                onClick={cancelTrace}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-red-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-red-700 cursor-pointer"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                Stop Generation ({liveTokens}t · {liveTps.toFixed(0)} tok/s)
              </button>
            ) : (
              <button
                onClick={() => void startTrace()}
                disabled={!sourceBase64}
                className="flex w-full items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold text-white transition-opacity disabled:opacity-40 cursor-pointer"
                style={{ background: 'var(--accent)' }}
              >
                <Sparkles className="h-4 w-4" />
                Trace to Vector SVG
              </button>
            )}

            {errorMsg && (
              <div className="rounded-lg border border-red-400/50 bg-red-500/10 p-2.5 text-xs text-red-600 dark:text-red-300">
                {errorMsg}
              </div>
            )}
          </div>

          {/* History */}
          <div className="mt-2 flex-1 border-t p-4" style={{ borderColor: 'var(--border)' }}>
            <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--fg-muted)' }}>
              <History className="h-3.5 w-3.5" />
              Recent Traces ({history.length})
            </div>
            <div className="space-y-1.5">
              {history.length === 0 ? (
                <p className="text-xs" style={{ color: 'var(--fg-muted)' }}>
                  Completed traces are saved locally in SQLite.
                </p>
              ) : (
                history.map((h) => (
                  <div
                    key={h.id}
                    onClick={() => void openHistoryItem(h.id)}
                    className="group flex items-center justify-between rounded-lg border px-2.5 py-2 text-xs cursor-pointer hover:border-[#d97757]"
                    style={{ borderColor: 'var(--border)', background: 'var(--surface-muted)' }}
                  >
                    <div className="min-w-0">
                      <div className="truncate font-medium">{h.filename}</div>
                      <div className="text-[11px]" style={{ color: 'var(--fg-muted)' }}>
                        {(h.svg_bytes / 1024).toFixed(1)} KB · {h.decode_tps.toFixed(0)} tok/s
                      </div>
                    </div>
                    <button
                      onClick={(e) => void deleteHistoryItem(e, h.id)}
                      className="opacity-0 group-hover:opacity-100 p-1 hover:text-red-500 cursor-pointer"
                      title="Delete"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        </aside>

        {/* Main Workspace */}
        <main className="flex min-w-0 flex-1 flex-col">
          {/* Toolbar */}
          <div
            className="flex h-11 shrink-0 items-center justify-between border-b px-4 text-xs"
            style={{ borderColor: 'var(--border)', background: 'var(--surface)' }}
          >
            <div className="flex items-center gap-1">
              {(
                [
                  { id: 'split', label: 'Split Compare', icon: Columns2 },
                  { id: 'vector', label: 'Vector Only', icon: Eye },
                  { id: 'code', label: 'SVG Source', icon: Code2 },
                ] as const
              ).map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  onClick={() => setViewMode(id)}
                  className="flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-medium cursor-pointer"
                  style={{
                    background: viewMode === id ? 'var(--surface-muted)' : 'transparent',
                    color: viewMode === id ? 'var(--accent)' : 'var(--fg-muted)',
                  }}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              {viewMode !== 'code' && (
                <>
                  <div className="flex rounded-lg border p-0.5" style={{ borderColor: 'var(--border)' }}>
                    {(['checker', 'light', 'dark'] as const).map((bg) => (
                      <button
                        key={bg}
                        onClick={() => setCanvasBg(bg)}
                        className="rounded px-2 py-0.5 text-[11px] capitalize cursor-pointer"
                        style={{
                          background: canvasBg === bg ? 'var(--surface-muted)' : 'transparent',
                          color: canvasBg === bg ? 'var(--fg)' : 'var(--fg-muted)',
                        }}
                      >
                        {bg}
                      </button>
                    ))}
                  </div>
                  <div className="flex items-center gap-1">
                    <button
                      onClick={() => setZoom((z) => Math.max(25, z - 25))}
                      className="rounded border p-1 cursor-pointer"
                      style={{ borderColor: 'var(--border)' }}
                    >
                      <ZoomOut className="h-3.5 w-3.5" />
                    </button>
                    <span className="w-10 text-center font-mono text-[11px]">{zoom}%</span>
                    <button
                      onClick={() => setZoom((z) => Math.min(300, z + 25))}
                      className="rounded border p-1 cursor-pointer"
                      style={{ borderColor: 'var(--border)' }}
                    >
                      <ZoomIn className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </>
              )}

              <button
                onClick={() => void copySvg()}
                disabled={!previewSvg}
                className="flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-medium disabled:opacity-40 cursor-pointer"
                style={{ borderColor: 'var(--border)' }}
              >
                {copied ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? 'Copied' : 'Copy SVG'}
              </button>
              <button
                onClick={downloadSvg}
                disabled={!previewSvg}
                className="flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-medium text-white disabled:opacity-40 cursor-pointer"
                style={{ background: 'var(--accent)' }}
              >
                <Download className="h-3.5 w-3.5" />
                Export .svg
              </button>
            </div>
          </div>

          {/* Canvas / Code Stage */}
          <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-auto p-6">
            {viewMode === 'code' ? (
              <pre
                className="h-full w-full overflow-auto rounded-xl border p-4 font-mono text-xs leading-relaxed"
                style={{ borderColor: 'var(--border)', background: 'var(--surface)' }}
              >
                {rawText || '<!-- Generated SVG source will stream here live -->'}
              </pre>
            ) : !sourceUrl && !svgDataUrl ? (
              <div className="max-w-lg text-center space-y-5" style={{ color: 'var(--fg-muted)' }}>
                <div className="space-y-2">
                  <ImageIcon className="mx-auto h-10 w-10 opacity-30" />
                  <p className="text-sm font-medium" style={{ color: 'var(--fg)' }}>
                    Upload, paste, or pick a preset sample to start tracing
                  </p>
                  <p className="text-xs">Runs 100% locally on Apple Silicon via Native Metal 4 AOT shaders</p>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-left">
                  {PRESET_SAMPLES.map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => void loadSample(s)}
                      className="group overflow-hidden rounded-xl border p-1.5 transition-all hover:-translate-y-0.5 hover:border-[#d97757] cursor-pointer"
                      style={{ borderColor: 'var(--border)', background: 'var(--surface)' }}
                    >
                      <img
                        src={s.url}
                        alt={s.label}
                        className="aspect-square w-full rounded-lg object-cover"
                      />
                      <div className="mt-1.5 px-0.5">
                        <div className="truncate text-[11px] font-medium" style={{ color: 'var(--fg)' }}>
                          {s.label}
                        </div>
                        <div className="text-[10px]">{s.tag}</div>
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            ) : viewMode === 'vector' ? (
              <div
                className={`relative overflow-hidden rounded-2xl border shadow-sm ${bgClass}`}
                style={{
                  borderColor: 'var(--border)',
                  width: `${Math.round((560 * zoom) / 100)}px`,
                  height: `${Math.round((560 * zoom) / 100)}px`,
                }}
              >
                {svgDataUrl ? (
                  <img src={svgDataUrl} alt="Generated SVG" className="h-full w-full object-contain" />
                ) : (
                  <div className="flex h-full items-center justify-center text-xs" style={{ color: 'var(--fg-muted)' }}>
                    {running ? <Loader2 className="h-5 w-5 animate-spin" /> : 'Click "Trace to Vector SVG"'}
                  </div>
                )}
              </div>
            ) : (
              <div className="flex flex-col items-center gap-3">
                <div
                  className={`relative select-none overflow-hidden rounded-2xl border shadow-sm ${bgClass}`}
                  style={{
                    borderColor: 'var(--border)',
                    width: `${Math.round((560 * zoom) / 100)}px`,
                    height: `${Math.round((560 * zoom) / 100)}px`,
                  }}
                >
                  {/* Base layer: Original image */}
                  {sourceUrl && (
                    <img
                      src={sourceUrl}
                      alt="Original"
                      className="pointer-events-none absolute inset-0 h-full w-full object-contain"
                    />
                  )}
                  {/* Clipped overlay: Generated SVG */}
                  {svgDataUrl && (
                    <div
                      className="pointer-events-none absolute inset-0 overflow-hidden"
                      style={{ clipPath: `inset(0 0 0 ${splitPos}%)` }}
                    >
                      <img
                        src={svgDataUrl}
                        alt="Vector SVG"
                        className="h-full w-full object-contain"
                      />
                    </div>
                  )}
                  {/* Split divider */}
                  {svgDataUrl && (
                    <div
                      className="pointer-events-none absolute top-0 bottom-0 w-0.5"
                      style={{ left: `${splitPos}%`, background: 'var(--accent)' }}
                    />
                  )}
                  <span className="absolute left-3 top-3 rounded bg-black/55 px-2 py-0.5 text-[10px] font-medium text-white">
                    Original
                  </span>
                  {svgDataUrl && (
                    <span
                      className="absolute right-3 top-3 rounded px-2 py-0.5 text-[10px] font-medium text-white"
                      style={{ background: 'var(--accent)' }}
                    >
                      Vector SVG
                    </span>
                  )}
                </div>
                {svgDataUrl && (
                  <div className="flex w-72 items-center gap-2 text-[11px]" style={{ color: 'var(--fg-muted)' }}>
                    <span>Original</span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={splitPos}
                      onChange={(e) => setSplitPos(parseInt(e.target.value, 10))}
                      className="flex-1 accent-[#d97757]"
                    />
                    <span>SVG</span>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Bottom Telemetry Bar */}
          <footer
            className="flex min-h-10 shrink-0 flex-wrap items-center justify-between gap-2 border-t px-4 py-1.5 text-[11px]"
            style={{ borderColor: 'var(--border)', background: 'var(--surface)', color: 'var(--fg-muted)' }}
          >
            <div className="flex items-center gap-3">
              <span className="flex items-center gap-1.5 font-medium" style={{ color: 'var(--fg)' }}>
                {running && <Loader2 className="h-3 w-3 animate-spin" style={{ color: 'var(--accent)' }} />}
                {stageText}
              </span>
              {liveTokens > 0 && (
                <span className="font-mono">
                  {liveTokens} tok · {liveTps.toFixed(1)} tok/s
                </span>
              )}
              {result?.metrics && result.metrics.total_ms > 0 && (
                <span className="font-mono">
                  total {(result.metrics.total_ms / 1000).toFixed(2)}s
                </span>
              )}
            </div>

            {result?.stats && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-mono font-medium" style={{ color: 'var(--fg)' }}>
                  {(result.stats.bytes / 1024).toFixed(1)} KB · {result.stats.total_elements} els
                </span>
                {Object.entries(result.stats.tag_counts)
                  .slice(0, 6)
                  .map(([tag, cnt]) => (
                    <span
                      key={tag}
                      className="rounded px-1.5 py-0.5 font-mono text-[10px]"
                      style={{ background: 'var(--surface-muted)' }}
                    >
                      &lt;{tag}&gt;×{cnt}
                    </span>
                  ))}
              </div>
            )}
          </footer>
        </main>
      </div>
    </div>
  );
}
