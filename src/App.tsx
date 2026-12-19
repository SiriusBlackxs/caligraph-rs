import React, { useCallback, useEffect, useRef, useState } from 'react';
import type { GlyphRole } from './data/glyphTemplates';
import {
  beautifyClusterWithContext,
  estimateReferenceXHeight,
  type BeautifyStrength,
  type StrokeSemanticHint,
} from './engine/calligraphy';
import { AsyncClusterWorker, type AiClusterPayload, type ClusterBeautifiedEvent } from './engine/clustering';
import { StylusOneEuroFilter } from './engine/filters';
import { HistoryStack, type ClusterId, type StrokeId } from './engine/history';
import { predictNextFrame, VelocityPressureEstimator, type StrokePoint } from './engine/prediction';
import {
  drawBackground,
  drawCrosshair,
  drawHighlighterStroke,
  drawRibbonStroke,
  hexToRgba,
  renderStrokeWidth,
} from './engine/renderer';
import {
  buildArrowPoints,
  buildEllipsePoints,
  buildLinePoints,
  buildRectPoints,
  hitTestStroke,
} from './engine/shapes';
import {
  encodeXoppGzip,
  importXoppGzip,
  type CanvasBackground,
  type ExportStroke,
  type StrokeTool,
} from './engine/xopp';

type DrawMode = 'calligraphy' | 'freehand';
type ActiveTool =
  | 'pen'
  | 'highlighter'
  | 'eraser'
  | 'select'
  | 'line'
  | 'arrow'
  | 'rectangle'
  | 'ellipse'
  | 'pan';

interface CanvasStroke {
  id: StrokeId;
  mode: DrawMode;
  tool: StrokeTool;
  color: string;
  baseWidth: number;
  rawPoints: StrokePoint[];
  displayPoints: StrokePoint[];
  isBeautified: boolean;
  clusterId: ClusterId | null;
  semanticHint: StrokeSemanticHint | null;
  deleted: boolean;
}

interface AiCorrectionDto {
  id: StrokeId;
  glyph: string;
  role: GlyphRole;
  oversized_or_misplaced: boolean;
  target_height_ratio: number;
}

interface AiResponseDto {
  cluster_id: ClusterId;
  recognized_text: string | null;
  stroke_corrections?: AiCorrectionDto[];
}

const DARK_INK = '#f4f4f5';
const LIGHT_INK = '#18181b';
const DARK_AMBER = '#f59e0b';
const LIGHT_AMBER = '#b45309';

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const canvasWrapRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // React UI state (mirrors CaligraphApp controls & sidebars)
  const [mode, setMode] = useState<DrawMode>('calligraphy');
  const [activeTool, setActiveTool] = useState<ActiveTool>('pen');
  const [strength, setStrength] = useState<BeautifyStrength>('medium');
  const [background, setBackgroundState] = useState<CanvasBackground>('dark_mode');
  const [inkColor, setInkColor] = useState<string>(DARK_INK);
  const [highlighterColor, setHighlighterColor] = useState<string>('#facc15');
  const [baseWidth, setBaseWidth] = useState<number>(3.2);
  const [settleDelayMs, setSettleDelayMs] = useState<number>(1500);
  const [contextAiEnabled, setContextAiEnabled] = useState<boolean>(true);
  const [canUndo, setCanUndo] = useState<boolean>(false);
  const [canRedo, setCanRedo] = useState<boolean>(false);
  const [selectionCount, setSelectionCount] = useState<number>(0);
  const [counts, setCounts] = useState<{ active: number; beautified: number }>({ active: 0, beautified: 0 });
  const [transcript, setTranscript] = useState<string[]>([]);
  const [statusToast, setStatusToast] = useState<string | null>(null);

  // Mutable high-frequency canvas engine state (zero React re-renders during drawing)
  const startTimeRef = useRef<number>(performance.now());
  const strokesRef = useRef<CanvasStroke[]>([]);
  const strokeIndexRef = useRef<Map<StrokeId, number>>(new Map());
  const nextStrokeIdRef = useRef<StrokeId>(1);
  const historyRef = useRef<HistoryStack>(new HistoryStack());
  const workerRef = useRef<AsyncClusterWorker | null>(null);

  const activePointsRef = useRef<StrokePoint[]>([]);
  const isDrawingRef = useRef<boolean>(false);
  const isPanningRef = useRef<boolean>(false);
  const lastPanPointerRef = useRef<[number, number] | null>(null);
  const isErasingRef = useRef<boolean>(false);
  const erasedInGestureRef = useRef<StrokeId[]>([]);
  const shapeDragRef = useRef<[number, number, number, number] | null>(null);
  const selectedIdsRef = useRef<StrokeId[]>([]);
  const selectMarqueeRef = useRef<[number, number, number, number] | null>(null);
  const moveDragRef = useRef<[number, number, number, number] | null>(null);
  const pointerPosRef = useRef<[number, number] | null>(null);
  const pointerHoverRef = useRef<boolean>(false);

  const panRef = useRef<[number, number]>([0, 0]);
  const zoomRef = useRef<number>(1.0);
  const filterRef = useRef<StylusOneEuroFilter>(new StylusOneEuroFilter(1.3, 0.035));
  const pressureEstRef = useRef<VelocityPressureEstimator>(new VelocityPressureEstimator());

  // Mirror current UI settings into refs for imperative handlers/worker callbacks
  const modeRef = useRef(mode);
  const toolRef = useRef(activeTool);
  const strengthRef = useRef(strength);
  const bgRef = useRef(background);
  const inkRef = useRef(inkColor);
  const hlRef = useRef(highlighterColor);
  const widthRef = useRef(baseWidth);
  const contextAiRef = useRef(contextAiEnabled);
  const toastTimerRef = useRef<number | null>(null);

  modeRef.current = mode;
  toolRef.current = activeTool;
  strengthRef.current = strength;
  bgRef.current = background;
  inkRef.current = inkColor;
  hlRef.current = highlighterColor;
  widthRef.current = baseWidth;
  contextAiRef.current = contextAiEnabled;

  const showToast = useCallback((msg: string) => {
    setStatusToast(msg);
    if (toastTimerRef.current !== null) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setStatusToast(null), 3500);
  }, []);

  const syncUiMeta = useCallback(() => {
    let active = 0;
    let beautified = 0;
    for (const s of strokesRef.current) {
      if (!s.deleted) {
        active++;
        if (s.isBeautified) beautified++;
      }
    }
    setCounts({ active, beautified });
    setCanUndo(historyRef.current.canUndo());
    setCanRedo(historyRef.current.canRedo());
    setSelectionCount(selectedIdsRef.current.length);
  }, []);

  const computePageRefXHeight = useCallback((excludeIds?: Set<StrokeId>): number | null => {
    const pick = (exclude?: Set<StrokeId>) => {
      const list: Array<[StrokePoint[], StrokeSemanticHint | null]> = [];
      for (const s of strokesRef.current) {
        if (s.deleted || s.mode !== 'calligraphy' || s.tool !== 'pen') continue;
        if (exclude && exclude.has(s.id)) continue;
        const pts = s.rawPoints.length >= 2 ? s.rawPoints : s.displayPoints;
        list.push([pts, s.semanticHint]);
      }
      return list;
    };
    if (excludeIds) {
      const others = pick(excludeIds);
      if (others.length >= 3) return estimateReferenceXHeight(others);
    }
    const all = pick();
    return all.length < 3 ? null : estimateReferenceXHeight(all);
  }, []);

  const appendTranscript = useCallback((line: string) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    setTranscript((prev) => {
      const next = [...prev, trimmed];
      return next.length > 120 ? next.slice(next.length - 120) : next;
    });
  }, []);

  const selectionBounds = useCallback((): [number, number, number, number] | null => {
    if (selectedIdsRef.current.length === 0) return null;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const id of selectedIdsRef.current) {
      const idx = strokeIndexRef.current.get(id);
      if (idx === undefined) continue;
      const s = strokesRef.current[idx];
      if (s.deleted) continue;
      for (const p of s.displayPoints) {
        if (p.x < minX) minX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.x > maxX) maxX = p.x;
        if (p.y > maxY) maxY = p.y;
      }
    }
    return Number.isFinite(minX) ? [minX, minY, maxX, maxY] : null;
  }, []);

  const buildShapePoints = useCallback(
    (x0: number, y0: number, x1: number, y1: number, tS: number): StrokePoint[] => {
      switch (toolRef.current) {
        case 'line':
          return buildLinePoints(x0, y0, x1, y1, tS);
        case 'arrow':
          return buildArrowPoints(x0, y0, x1, y1, tS);
        case 'rectangle':
          return buildRectPoints(x0, y0, x1, y1, tS);
        case 'ellipse':
          return buildEllipsePoints(x0, y0, x1, y1, tS);
        default:
          return [];
      }
    },
    [],
  );

  // Worker beautification callback
  const handleClusterBeautified = useCallback(
    (evt: ClusterBeautifiedEvent) => {
      const changes: Array<{ id: StrokeId; rawPts: StrokePoint[]; beautifiedPts: StrokePoint[] }> = [];
      for (const [id, newPts] of evt.strokeUpdates) {
        if (newPts.length === 0) continue;
        const idx = strokeIndexRef.current.get(id);
        if (idx === undefined) continue;
        const s = strokesRef.current[idx];
        if (!s.deleted && s.mode === 'calligraphy' && s.tool === 'pen') {
          changes.push({ id, rawPts: s.rawPoints, beautifiedPts: newPts });
          s.displayPoints = newPts;
          s.isBeautified = true;
          s.clusterId = evt.clusterId;
        }
      }
      if (changes.length > 0) {
        historyRef.current.push({ type: 'beautify_cluster', changes });
        if (evt.recognized.trim()) appendTranscript(evt.recognized);
        syncUiMeta();
      }
    },
    [appendTranscript, syncUiMeta],
  );

  // Optional server-side Gemini context callback (ports ai_bridge.rs)
  const handleAiCluster = useCallback(
    (payload: AiClusterPayload) => {
      if (!contextAiRef.current) return;
      void fetch('/api/ai/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
        .then(async (resp) => {
          if (!resp.ok) return null;
          return (await resp.json()) as AiResponseDto;
        })
        .then((res) => {
          if (!res || !contextAiRef.current || !res.stroke_corrections?.length) return;
          const hints: StrokeSemanticHint[] = res.stroke_corrections.map((c) => ({
            id: c.id,
            glyph: c.glyph.trim().charAt(0) || null,
            role: c.role,
            oversizedOrMisplaced: c.oversized_or_misplaced,
            targetHeightRatio: Number.isFinite(c.target_height_ratio) ? c.target_height_ratio : null,
          }));
          const group: Array<[StrokeId, StrokePoint[]]> = [];
          const ex = new Set<StrokeId>();
          for (const hint of hints) {
            const idx = strokeIndexRef.current.get(hint.id);
            if (idx === undefined) continue;
            const s = strokesRef.current[idx];
            if (!s.deleted && s.mode === 'calligraphy' && s.tool === 'pen') {
              s.semanticHint = hint;
              group.push([s.id, s.rawPoints]);
              ex.add(s.id);
            }
          }
          if (group.length === 0) return;
          const refXH = computePageRefXHeight(ex);
          const updates = beautifyClusterWithContext(group, strengthRef.current, hints, refXH);
          for (const [id, newPts] of updates) {
            const idx = strokeIndexRef.current.get(id);
            if (idx !== undefined) {
              strokesRef.current[idx].displayPoints = newPts;
              strokesRef.current[idx].isBeautified = true;
            }
          }
          if (res.recognized_text?.trim()) {
            appendTranscript(res.recognized_text);
            showToast(`Contesto: "${res.recognized_text.trim()}"`);
          }
          syncUiMeta();
        })
        .catch(() => {
          // Non-blocking: local Int8 recognizer remains active if server AI is unreachable
        });
    },
    [appendTranscript, computePageRefXHeight, showToast, syncUiMeta],
  );

  // Spawn cluster worker
  useEffect(() => {
    const worker = new AsyncClusterWorker(settleDelayMs, handleClusterBeautified, handleAiCluster);
    workerRef.current = worker;
    return () => {
      worker.dispose();
      workerRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Main requestAnimationFrame canvas loop
  useEffect(() => {
    let rafId = 0;
    const render = () => {
      const canvas = canvasRef.current;
      const wrap = canvasWrapRef.current;
      if (canvas && wrap) {
        const rect = wrap.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        const targetW = Math.max(1, Math.floor(rect.width * dpr));
        const targetH = Math.max(1, Math.floor(rect.height * dpr));
        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          const w = rect.width;
          const h = rect.height;
          const [panX, panY] = panRef.current;
          const zoom = zoomRef.current;
          const cx = w * 0.5;
          const cy = h * 0.5;
          const toScreen = (wx: number, wy: number): [number, number] => [
            cx + wx * zoom + panX,
            cy + wy * zoom + panY,
          ];

          drawBackground(ctx, w, h, bgRef.current, panX, panY, zoom);

          // Committed strokes: highlighters pass under ink
          for (const highlightPass of [true, false]) {
            for (const s of strokesRef.current) {
              if (s.deleted || (s.tool === 'highlighter') !== highlightPass) continue;
              const sw = renderStrokeWidth(s.tool, s.baseWidth);
              if (highlightPass) {
                drawHighlighterStroke(ctx, s.displayPoints, sw, s.color, zoom, toScreen);
              } else {
                drawRibbonStroke(ctx, s.displayPoints, sw, s.color, zoom, toScreen);
              }
            }
          }

          // Active stroke + 1-frame kinematic prediction
          const activePts = activePointsRef.current;
          if (activePts.length > 0) {
            const isHl = toolRef.current === 'highlighter';
            const preview = activePts.slice();
            if (!isHl) {
              const pred = predictNextFrame(preview, 1.0 / 144.0);
              if (pred) preview.push(pred);
            }
            const sw = renderStrokeWidth(isHl ? 'highlighter' : 'pen', widthRef.current);
            const col = isHl ? hlRef.current : inkRef.current;
            if (isHl) {
              drawHighlighterStroke(ctx, preview, sw, col, zoom, toScreen);
            } else {
              drawRibbonStroke(ctx, preview, sw, col, zoom, toScreen);
            }
          }

          // Live geometric shape preview
          const sd = shapeDragRef.current;
          if (sd && Math.hypot(sd[2] - sd[0], sd[3] - sd[1]) > 2.0) {
            const pts = buildShapePoints(sd[0], sd[1], sd[2], sd[3], 0.0);
            drawRibbonStroke(ctx, pts, widthRef.current, inkRef.current, zoom, toScreen);
          }

          // Selection bounding box
          const sb = selectionBounds();
          if (sb) {
            const [sx0, sy0] = toScreen(sb[0], sb[1]);
            const [sx1, sy1] = toScreen(sb[2], sb[3]);
            ctx.save();
            ctx.strokeStyle = '#f59e0b';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.roundRect(sx0 - 10, sy0 - 10, sx1 - sx0 + 20, sy1 - sy0 + 20, 4);
            ctx.stroke();
            ctx.restore();
          }

          // Marquee rectangle
          const mq = selectMarqueeRef.current;
          if (mq) {
            const [x0, y0] = toScreen(Math.min(mq[0], mq[2]), Math.min(mq[1], mq[3]));
            const [x1, y1] = toScreen(Math.max(mq[0], mq[2]), Math.max(mq[1], mq[3]));
            ctx.save();
            ctx.fillStyle = 'rgba(56, 189, 248, 0.095)';
            ctx.strokeStyle = '#38bdf8';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.roundRect(x0, y0, x1 - x0, y1 - y0, 2);
            ctx.fill();
            ctx.stroke();
            ctx.restore();
          }

          // Custom writing cursor crosshair / ring
          if ((pointerHoverRef.current || isDrawingRef.current) && pointerPosRef.current) {
            const [px, py] = pointerPosRef.current;
            const t = toolRef.current;
            if (
              t === 'pen' ||
              t === 'line' ||
              t === 'arrow' ||
              t === 'rectangle' ||
              t === 'ellipse'
            ) {
              drawCrosshair(ctx, px, py);
              const r = Math.min(22, Math.max(3, widthRef.current * zoom * 1.6));
              ctx.save();
              ctx.strokeStyle = 'rgba(245, 158, 11, 0.82)';
              ctx.lineWidth = 1.2;
              ctx.beginPath();
              ctx.arc(px, py, r, 0, Math.PI * 2);
              ctx.stroke();
              ctx.restore();
            } else if (t === 'highlighter') {
              drawCrosshair(ctx, px, py);
              const r = Math.max(5, renderStrokeWidth('highlighter', widthRef.current) * zoom * 0.5);
              ctx.save();
              ctx.strokeStyle = hexToRgba(hlRef.current, 0.78);
              ctx.lineWidth = 1.5;
              ctx.beginPath();
              ctx.arc(px, py, r, 0, Math.PI * 2);
              ctx.stroke();
              ctx.restore();
            } else if (t === 'eraser') {
              ctx.save();
              ctx.strokeStyle = '#f87171';
              ctx.lineWidth = 1.5;
              ctx.beginPath();
              ctx.arc(px, py, 14, 0, Math.PI * 2);
              ctx.stroke();
              ctx.fillStyle = '#f87171';
              ctx.beginPath();
              ctx.arc(px, py, 1.8, 0, Math.PI * 2);
              ctx.fill();
              ctx.restore();
            }
          }
        }
      }
      rafId = window.requestAnimationFrame(render);
    };
    rafId = window.requestAnimationFrame(render);
    return () => window.cancelAnimationFrame(rafId);
  }, [buildShapePoints, selectionBounds]);

  // Actions
  const commitStroke = useCallback(
    (points: StrokePoint[], sMode: DrawMode, tool: StrokeTool, color: string, bw: number) => {
      if (points.length < 2) return;
      const id = nextStrokeIdRef.current++;
      const stroke: CanvasStroke = {
        id,
        mode: sMode,
        tool,
        color,
        baseWidth: bw,
        rawPoints: points.map((p) => ({ ...p })),
        displayPoints: points.map((p) => ({ ...p })),
        isBeautified: false,
        clusterId: null,
        semanticHint: null,
        deleted: false,
      };
      const idx = strokesRef.current.length;
      strokesRef.current.push(stroke);
      strokeIndexRef.current.set(id, idx);
      historyRef.current.push({ type: 'add_stroke', id });
      if (sMode === 'calligraphy' && tool === 'pen') {
        const ex = new Set<StrokeId>([id]);
        const pageRef = computePageRefXHeight(ex);
        workerRef.current?.setReferenceXHeight(pageRef);
        workerRef.current?.submitStroke(id, points);
      }
      syncUiMeta();
    },
    [computePageRefXHeight, syncUiMeta],
  );

  const eraseAt = useCallback((wx: number, wy: number) => {
    const thresh = Math.max(6.0, 14.0 / zoomRef.current);
    for (const s of strokesRef.current) {
      if (s.deleted) continue;
      if (hitTestStroke(s.displayPoints, wx, wy, thresh)) {
        s.deleted = true;
        workerRef.current?.cancelStroke(s.id);
        erasedInGestureRef.current.push(s.id);
      }
    }
  }, []);

  const handleSetBackground = useCallback((nextBg: CanvasBackground) => {
    const wasDark = bgRef.current === 'dark_mode';
    const willBeDark = nextBg === 'dark_mode';
    setBackgroundState(nextBg);
    bgRef.current = nextBg;

    if (wasDark !== willBeDark) {
      if (willBeDark && inkRef.current === LIGHT_INK) setInkColor(DARK_INK);
      else if (!willBeDark && inkRef.current === DARK_INK) setInkColor(LIGHT_INK);
      for (const s of strokesRef.current) {
        if (s.tool === 'highlighter') continue;
        if (!willBeDark && s.color === DARK_INK) s.color = LIGHT_INK;
        else if (willBeDark && s.color === LIGHT_INK) s.color = DARK_INK;
        else if (!willBeDark && s.color === DARK_AMBER) s.color = LIGHT_AMBER;
        else if (willBeDark && s.color === LIGHT_AMBER) s.color = DARK_AMBER;
      }
    }
  }, []);

  const handleSetStrength = useCallback(
    (nextStrength: BeautifyStrength) => {
      setStrength(nextStrength);
      strengthRef.current = nextStrength;
      workerRef.current?.setStrength(nextStrength);

      const byCluster = new Map<
        ClusterId,
        { group: Array<[StrokeId, StrokePoint[]]>; hints: StrokeSemanticHint[] }
      >();
      for (const s of strokesRef.current) {
        if (!s.deleted && s.isBeautified && s.mode === 'calligraphy' && s.tool === 'pen') {
          const cid = s.clusterId ?? 0;
          let entry = byCluster.get(cid);
          if (!entry) {
            entry = { group: [], hints: [] };
            byCluster.set(cid, entry);
          }
          entry.group.push([s.id, s.rawPoints]);
          if (s.semanticHint) entry.hints.push(s.semanticHint);
        }
      }
      const pageRef = computePageRefXHeight();
      workerRef.current?.setReferenceXHeight(pageRef);
      for (const { group, hints } of byCluster.values()) {
        for (const [id, newPts] of beautifyClusterWithContext(group, nextStrength, hints, pageRef)) {
          const idx = strokeIndexRef.current.get(id);
          if (idx !== undefined) strokesRef.current[idx].displayPoints = newPts;
        }
      }
    },
    [computePageRefXHeight],
  );

  const clearCanvas = useCallback(() => {
    for (const s of strokesRef.current) {
      workerRef.current?.cancelStroke(s.id);
    }
    strokesRef.current = [];
    strokeIndexRef.current.clear();
    selectedIdsRef.current = [];
    historyRef.current.clear();
    setTranscript([]);
    workerRef.current?.setReferenceXHeight(null);
    syncUiMeta();
  }, [syncUiMeta]);

  const undo = useCallback(() => {
    const action = historyRef.current.popUndo();
    if (!action) return;
    if (action.type === 'add_stroke') {
      workerRef.current?.cancelStroke(action.id);
      const idx = strokeIndexRef.current.get(action.id);
      if (idx !== undefined) strokesRef.current[idx].deleted = true;
    } else if (action.type === 'delete_strokes') {
      for (const id of action.ids) {
        const idx = strokeIndexRef.current.get(id);
        if (idx !== undefined) strokesRef.current[idx].deleted = false;
      }
    } else if (action.type === 'move_strokes') {
      for (const id of action.ids) {
        const idx = strokeIndexRef.current.get(id);
        if (idx === undefined) continue;
        for (const p of strokesRef.current[idx].rawPoints) {
          p.x -= action.dx;
          p.y -= action.dy;
        }
        for (const p of strokesRef.current[idx].displayPoints) {
          p.x -= action.dx;
          p.y -= action.dy;
        }
      }
    } else if (action.type === 'beautify_cluster') {
      for (const ch of action.changes) {
        const idx = strokeIndexRef.current.get(ch.id);
        if (idx === undefined) continue;
        strokesRef.current[idx].displayPoints = ch.rawPts;
        strokesRef.current[idx].isBeautified = false;
      }
    }
    syncUiMeta();
  }, [syncUiMeta]);

  const redo = useCallback(() => {
    const action = historyRef.current.popRedo();
    if (!action) return;
    if (action.type === 'add_stroke') {
      const idx = strokeIndexRef.current.get(action.id);
      if (idx !== undefined) strokesRef.current[idx].deleted = false;
    } else if (action.type === 'delete_strokes') {
      for (const id of action.ids) {
        workerRef.current?.cancelStroke(id);
        const idx = strokeIndexRef.current.get(id);
        if (idx !== undefined) strokesRef.current[idx].deleted = true;
      }
    } else if (action.type === 'move_strokes') {
      for (const id of action.ids) {
        const idx = strokeIndexRef.current.get(id);
        if (idx === undefined) continue;
        for (const p of strokesRef.current[idx].rawPoints) {
          p.x += action.dx;
          p.y += action.dy;
        }
        for (const p of strokesRef.current[idx].displayPoints) {
          p.x += action.dx;
          p.y += action.dy;
        }
      }
    } else if (action.type === 'beautify_cluster') {
      for (const ch of action.changes) {
        const idx = strokeIndexRef.current.get(ch.id);
        if (idx === undefined) continue;
        strokesRef.current[idx].displayPoints = ch.beautifiedPts;
        strokesRef.current[idx].isBeautified = true;
      }
    }
    syncUiMeta();
  }, [syncUiMeta]);

  const deleteSelection = useCallback(() => {
    if (selectedIdsRef.current.length === 0) return;
    const ids = selectedIdsRef.current.slice();
    selectedIdsRef.current = [];
    for (const id of ids) {
      workerRef.current?.cancelStroke(id);
      const idx = strokeIndexRef.current.get(id);
      if (idx !== undefined) strokesRef.current[idx].deleted = true;
    }
    historyRef.current.push({ type: 'delete_strokes', ids });
    syncUiMeta();
  }, [syncUiMeta]);

  // Keyboard shortcuts matching original desktop UX
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        redo();
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && selectedIdsRef.current.length > 0) {
        e.preventDefault();
        deleteSelection();
      } else if (!e.metaKey && !e.ctrlKey && e.key.toLowerCase() === 'v') {
        setActiveTool('select');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [deleteSelection, redo, undo]);

  // Pointer helpers
  const screenToWorld = (sx: number, sy: number, rect: DOMRect): [number, number] => {
    const cx = rect.width * 0.5;
    const cy = rect.height * 0.5;
    const [px, py] = panRef.current;
    const z = zoomRef.current;
    return [(sx - cx - px) / z, (sy - cy - py) / z];
  };

  const processSamples = (
    samples: Array<{ sx: number; sy: number; pressure: number | null; isPen: boolean }>,
    rect: DOMRect,
  ) => {
    const baseT = (performance.now() - startTimeRef.current) / 1000.0;
    const t = toolRef.current;

    for (let i = 0; i < samples.length; i++) {
      const samp = samples[i];
      const [wx, wy] = screenToWorld(samp.sx, samp.sy, rect);
      const tS = baseT + i * 0.0015;

      if (t === 'pen' || t === 'highlighter') {
        const pts = activePointsRef.current;
        if (pts.length > 0) {
          const last = pts[pts.length - 1];
          if (Math.hypot(wx - last.x, wy - last.y) < 0.75) continue;
        }
        const prev = pts.length > 0 ? pts[pts.length - 1] : null;
        const nativeP = samp.isPen ? samp.pressure : null;
        const [rawP] = pressureEstRef.current.resolvePressure(nativeP, prev, wx, wy, tS);
        const [fx, fy, fp] = filterRef.current.filterSample(wx, wy, rawP, tS);
        if (pts.length > 0) {
          const last = pts[pts.length - 1];
          if (Math.hypot(fx - last.x, fy - last.y) < 0.55) continue;
        }
        pts.push({ x: fx, y: fy, pressure: fp, t_s: tS });
      } else if (t === 'eraser') {
        isErasingRef.current = true;
        eraseAt(wx, wy);
      } else if (t === 'select') {
        const md = moveDragRef.current;
        const mq = selectMarqueeRef.current;
        if (md) {
          const dx = wx - md[0];
          const dy = wy - md[1];
          if (Math.abs(dx) > 0.01 || Math.abs(dy) > 0.01) {
            for (const sid of selectedIdsRef.current) {
              const idx = strokeIndexRef.current.get(sid);
              if (idx === undefined) continue;
              for (const p of strokesRef.current[idx].rawPoints) {
                p.x += dx;
                p.y += dy;
              }
              for (const p of strokesRef.current[idx].displayPoints) {
                p.x += dx;
                p.y += dy;
              }
            }
          }
          moveDragRef.current = [wx, wy, md[2] + dx, md[3] + dy];
        } else if (mq) {
          selectMarqueeRef.current = [mq[0], mq[1], wx, wy];
        } else {
          const sb = selectionBounds();
          const pad = 12.0 / zoomRef.current;
          if (sb && wx >= sb[0] - pad && wx <= sb[2] + pad && wy >= sb[1] - pad && wy <= sb[3] + pad) {
            moveDragRef.current = [wx, wy, 0, 0];
          } else {
            selectMarqueeRef.current = [wx, wy, wx, wy];
          }
        }
      } else if (t === 'line' || t === 'arrow' || t === 'rectangle' || t === 'ellipse') {
        const sd = shapeDragRef.current;
        shapeDragRef.current = sd ? [sd[0], sd[1], wx, wy] : [wx, wy, wx, wy];
      }
    }
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const wrap = canvasWrapRef.current;
    if (!wrap) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const rect = wrap.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    pointerPosRef.current = [sx, sy];
    pointerHoverRef.current = true;

    if (e.button === 1 || e.button === 2 || (e.button === 0 && toolRef.current === 'pan')) {
      isPanningRef.current = true;
      lastPanPointerRef.current = [sx, sy];
      return;
    }
    if (e.button !== 0) return;

    const t = toolRef.current;
    if (t === 'pen' || t === 'highlighter') {
      isDrawingRef.current = true;
      workerRef.current?.notifyActivity();
      activePointsRef.current = [];
      filterRef.current.reset();
      pressureEstRef.current.reset();
    }
    processSamples(
      [{ sx, sy, pressure: e.pressure || null, isPen: e.pointerType === 'pen' }],
      rect,
    );
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const wrap = canvasWrapRef.current;
    if (!wrap) return;
    const rect = wrap.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    pointerPosRef.current = [sx, sy];
    pointerHoverRef.current = true;

    if (isPanningRef.current && lastPanPointerRef.current) {
      const [lx, ly] = lastPanPointerRef.current;
      panRef.current = [panRef.current[0] + (sx - lx), panRef.current[1] + (sy - ly)];
      lastPanPointerRef.current = [sx, sy];
      return;
    }

    if (
      !isDrawingRef.current &&
      !isErasingRef.current &&
      !moveDragRef.current &&
      !selectMarqueeRef.current &&
      !shapeDragRef.current
    ) {
      return;
    }

    if (isDrawingRef.current) workerRef.current?.notifyActivity();

    const native = e.nativeEvent;
    const coalesced =
      typeof native.getCoalescedEvents === 'function' ? native.getCoalescedEvents() : [native];
    const samples = (coalesced.length > 0 ? coalesced : [native]).map((ev) => ({
      sx: ev.clientX - rect.left,
      sy: ev.clientY - rect.top,
      pressure: ev.pressure || null,
      isPen: ev.pointerType === 'pen',
    }));
    processSamples(samples, rect);
  };

  const handlePointerUp = () => {
    if (isPanningRef.current) {
      isPanningRef.current = false;
      lastPanPointerRef.current = null;
    }
    if (isDrawingRef.current) {
      isDrawingRef.current = false;
      const pts = activePointsRef.current;
      activePointsRef.current = [];
      const isHl = toolRef.current === 'highlighter';
      commitStroke(
        pts,
        isHl ? 'freehand' : modeRef.current,
        isHl ? 'highlighter' : 'pen',
        isHl ? hlRef.current : inkRef.current,
        widthRef.current,
      );
    }
    if (moveDragRef.current) {
      const [, , dx, dy] = moveDragRef.current;
      moveDragRef.current = null;
      if (Math.hypot(dx, dy) > 0.5 && selectedIdsRef.current.length > 0) {
        for (const sid of selectedIdsRef.current) workerRef.current?.cancelStroke(sid);
        for (const sid of selectedIdsRef.current) {
          const idx = strokeIndexRef.current.get(sid);
          if (idx === undefined) continue;
          const s = strokesRef.current[idx];
          if (!s.deleted && s.mode === 'calligraphy' && s.tool === 'pen') {
            workerRef.current?.submitStroke(sid, s.rawPoints);
          }
        }
        historyRef.current.push({
          type: 'move_strokes',
          ids: selectedIdsRef.current.slice(),
          dx,
          dy,
        });
        syncUiMeta();
      }
    }
    if (selectMarqueeRef.current) {
      const [x0, y0, x1, y1] = selectMarqueeRef.current;
      selectMarqueeRef.current = null;
      const rx0 = Math.min(x0, x1);
      const ry0 = Math.min(y0, y1);
      const rx1 = Math.max(x0, x1);
      const ry1 = Math.max(y0, y1);
      if (Math.hypot(x1 - x0, y1 - y0) < 6.0) {
        const thresh = Math.max(6.0, 14.0 / zoomRef.current);
        let hit: StrokeId | null = null;
        for (let i = strokesRef.current.length - 1; i >= 0; i--) {
          const s = strokesRef.current[i];
          if (!s.deleted && hitTestStroke(s.displayPoints, x0, y0, thresh)) {
            hit = s.id;
            break;
          }
        }
        selectedIdsRef.current = hit !== null ? [hit] : [];
      } else {
        selectedIdsRef.current = strokesRef.current
          .filter((s) => {
            if (s.deleted || s.displayPoints.length === 0) return false;
            let bx0 = Infinity;
            let by0 = Infinity;
            let bx1 = -Infinity;
            let by1 = -Infinity;
            for (const p of s.displayPoints) {
              if (p.x < bx0) bx0 = p.x;
              if (p.y < by0) by0 = p.y;
              if (p.x > bx1) bx1 = p.x;
              if (p.y > by1) by1 = p.y;
            }
            return !(bx1 < rx0 || bx0 > rx1 || by1 < ry0 || by0 > ry1);
          })
          .map((s) => s.id);
      }
      syncUiMeta();
    }
    if (shapeDragRef.current) {
      const [x0, y0, x1, y1] = shapeDragRef.current;
      shapeDragRef.current = null;
      if (Math.hypot(x1 - x0, y1 - y0) > 4.0) {
        const tS = (performance.now() - startTimeRef.current) / 1000.0;
        const pts = buildShapePoints(x0, y0, x1, y1, tS);
        commitStroke(pts, 'freehand', 'pen', inkRef.current, widthRef.current);
      }
    }
    if (isErasingRef.current) {
      isErasingRef.current = false;
      const erased = erasedInGestureRef.current;
      erasedInGestureRef.current = [];
      if (erased.length > 0) {
        historyRef.current.push({ type: 'delete_strokes', ids: erased });
        syncUiMeta();
      }
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    const wrap = canvasWrapRef.current;
    if (!wrap) return;
    e.preventDefault();
    const rect = wrap.getBoundingClientRect();
    const prevZoom = zoomRef.current;
    const factor = Math.min(1.15, Math.max(0.85, 1.0 - e.deltaY * 0.0015));
    const nextZoom = Math.min(4.0, Math.max(0.25, prevZoom * factor));
    const anchorX = e.clientX - rect.left - rect.width * 0.5;
    const anchorY = e.clientY - rect.top - rect.height * 0.5;
    const scale = nextZoom / prevZoom;
    panRef.current = [
      anchorX - (anchorX - panRef.current[0]) * scale,
      anchorY - (anchorY - panRef.current[1]) * scale,
    ];
    zoomRef.current = nextZoom;
  };

  // .xopp Import / Export
  const handleExportXopp = () => {
    const exportStrokes: ExportStroke[] = strokesRef.current
      .filter((s) => !s.deleted)
      .map((s) => ({
        tool: s.tool,
        colorHex: s.color,
        baseWidth: s.baseWidth,
        points: s.displayPoints,
      }));
    const bytes = encodeXoppGzip(exportStrokes, bgRef.current);
    const blob = new Blob([bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer], {
      type: 'application/gzip',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'appunti.xopp';
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast('Esportato: appunti.xopp');
  };

  const handleImportXoppFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const buf = new Uint8Array(await file.arrayBuffer());
      const doc = importXoppGzip(buf);
      clearCanvas();
      handleSetBackground(doc.background);
      for (const s of doc.strokes) {
        const id = nextStrokeIdRef.current++;
        const idx = strokesRef.current.length;
        strokesRef.current.push({
          id,
          mode: 'freehand',
          tool: s.tool,
          color: s.colorHex,
          baseWidth: s.baseWidth,
          rawPoints: s.points.map((p) => ({ ...p })),
          displayPoints: s.points,
          isBeautified: false,
          clusterId: null,
          semanticHint: null,
          deleted: false,
        });
        strokeIndexRef.current.set(id, idx);
      }
      syncUiMeta();
      showToast(`Aperto: ${file.name}`);
    } catch {
      showToast('Errore lettura file .xopp');
    }
  };

  const inkPalette: Array<[string, string]> =
    background === 'dark_mode'
      ? [
          ['Bianco', '#f4f4f5'],
          ['Ambra', '#f59e0b'],
          ['Blu', '#38bdf8'],
          ['Smeraldo', '#34d399'],
        ]
      : [
          ['Nero', '#18181b'],
          ['Ambra', '#b45309'],
          ['Blu', '#2563eb'],
          ['Verde', '#059669'],
        ];

  const toolItems: Array<[ActiveTool, string]> = [
    ['pen', 'Penna'],
    ['highlighter', 'Evidenziatore'],
    ['eraser', 'Gomma'],
    ['select', 'Selezione'],
    ['line', 'Linea'],
    ['arrow', 'Freccia'],
    ['rectangle', 'Rettangolo'],
    ['ellipse', 'Cerchio'],
    ['pan', 'Sposta'],
  ];

  const canvasCursor =
    activeTool === 'pan' ? 'grab' : activeTool === 'select' ? 'default' : 'none';

  return (
    <div className="app-shell">
      <input
        ref={fileInputRef}
        type="file"
        accept=".xopp,.xoj,.xml"
        style={{ display: 'none' }}
        onChange={handleImportXoppFile}
      />

      <header className="toolbar">
        <h1 className="toolbar-heading">caligraph-rs</h1>
        <span className="sep-v" />

        <button
          className={`ui-sel ${mode === 'calligraphy' ? 'active' : ''}`}
          onClick={() => setMode('calligraphy')}
        >
          Calligrafia
        </button>
        <button
          className={`ui-sel ${mode === 'freehand' ? 'active' : ''}`}
          onClick={() => setMode('freehand')}
        >
          Disegno Libero
        </button>

        <span className="sep-v" />
        <span className="ui-label">Forza AI:</span>
        {(
          [
            ['weak', 'Debole'],
            ['medium', 'Medio'],
            ['strong', 'Forte'],
          ] as Array<[BeautifyStrength, string]>
        ).map(([lvl, label]) => (
          <button
            key={lvl}
            className={`ui-sel ${strength === lvl ? 'active' : ''}`}
            onClick={() => handleSetStrength(lvl)}
          >
            {label}
          </button>
        ))}

        <label className="ui-check">
          <input
            type="checkbox"
            checked={contextAiEnabled}
            onChange={(e) => setContextAiEnabled(e.target.checked)}
          />
          Contesto AI
        </label>

        <span className="sep-v" />
        <button className="ui-btn" disabled={!canUndo} onClick={undo}>
          Annulla
        </button>
        <button className="ui-btn" disabled={!canRedo} onClick={redo}>
          Ripristina
        </button>

        <span className="sep-v" />
        <div className="slider-wrap">
          <span>Cluster:</span>
          <input
            type="range"
            min={500}
            max={3500}
            step={50}
            value={settleDelayMs}
            onChange={(e) => {
              const v = Number(e.target.value);
              setSettleDelayMs(v);
              workerRef.current?.setSettleDelayMs(v);
            }}
          />
          <span className="slider-val">{settleDelayMs} ms</span>
        </div>

        <span className="sep-v" />
        {(
          [
            ['S', 2.3],
            ['M', 3.2],
            ['L', 4.5],
          ] as Array<[string, number]>
        ).map(([label, w]) => (
          <button
            key={label}
            className={`ui-sel ${Math.abs(baseWidth - w) < 0.05 ? 'active' : ''}`}
            onClick={() => setBaseWidth(w)}
          >
            {label}
          </button>
        ))}

        <span className="sep-v" />
        {(
          [
            ['dark_mode', 'Dark'],
            ['white_paper', 'Carta'],
            ['dotted_grid', 'Punti'],
            ['lined_paper', 'Righe'],
            ['graph_grid', 'Quadri'],
          ] as Array<[CanvasBackground, string]>
        ).map(([bg, label]) => (
          <button
            key={bg}
            className={`ui-sel ${background === bg ? 'active' : ''}`}
            onClick={() => handleSetBackground(bg)}
          >
            {label}
          </button>
        ))}

        <span className="sep-v" />
        <button className="ui-btn" onClick={clearCanvas}>
          Pulisci
        </button>
        <button className="ui-btn" onClick={() => fileInputRef.current?.click()}>
          Apri .xopp
        </button>
        <button className="ui-btn" onClick={handleExportXopp}>
          Esporta .xopp
        </button>

        <span className="sep-v" />
        <span className="toolbar-stats">
          {counts.active} tratti · {counts.beautified} calligrafici
        </span>
        {statusToast && <span className="toolbar-toast">{statusToast}</span>}
      </header>

      <div className="workspace">
        <aside className="left-panel">
          <div className="panel-section-title">Strumenti</div>
          <div className="sep-h" />
          {toolItems.map(([tool, label]) => (
            <button
              key={tool}
              className={`ui-sel ${activeTool === tool ? 'active' : ''}`}
              onClick={() => {
                setActiveTool(tool);
                if (tool !== 'select') {
                  selectedIdsRef.current = [];
                  syncUiMeta();
                }
              }}
            >
              {label}
            </button>
          ))}
          {selectionCount > 0 && (
            <>
              <div style={{ height: 6 }} />
              <button className="ui-btn" onClick={deleteSelection}>
                Elimina sel.
              </button>
            </>
          )}

          <div style={{ height: 8 }} />
          <div className="sep-h" />
          <div className="panel-section-title">Inchiostro</div>
          {inkPalette.map(([name, c]) => (
            <button
              key={name}
              className={`ui-sel ${inkColor === c ? 'active' : ''}`}
              onClick={() => setInkColor(c)}
            >
              <span className="swatch-row">
                <span className="swatch-dot" style={{ background: c }} />
                {name}
              </span>
            </button>
          ))}

          {activeTool === 'highlighter' && (
            <>
              <div style={{ height: 6 }} />
              <div className="sep-h" />
              <div className="panel-section-title">Evidenz.</div>
              {(
                [
                  ['Giallo', '#facc15'],
                  ['Ciano', '#38bdf8'],
                  ['Rosa', '#f472b6'],
                ] as Array<[string, string]>
              ).map(([name, c]) => (
                <button
                  key={name}
                  className={`ui-sel ${highlighterColor === c ? 'active' : ''}`}
                  onClick={() => setHighlighterColor(c)}
                >
                  <span className="swatch-row">
                    <span className="swatch-dot" style={{ background: c }} />
                    {name}
                  </span>
                </button>
              ))}
            </>
          )}
        </aside>

        <main ref={canvasWrapRef} className="canvas-wrap">
          <canvas
            ref={canvasRef}
            style={{ cursor: canvasCursor }}
            onContextMenu={(e) => e.preventDefault()}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            onPointerLeave={() => {
              pointerHoverRef.current = false;
            }}
            onWheel={handleWheel}
          />
        </main>

        <aside className="right-panel">
          <div className="right-header">
            <strong>Testo riconosciuto</strong>
            {transcript.length > 0 && (
              <button
                className="ui-btn"
                onClick={() => {
                  void navigator.clipboard?.writeText(transcript.join('\n'));
                  showToast('Testo copiato');
                }}
              >
                Copia
              </button>
            )}
          </div>
          <div className="sep-h" />
          <div className="transcript-scroll">
            {transcript.length === 0 ? (
              <div className="transcript-empty">
                Scrivi con mouse o tavoletta: il testo riconosciuto compare qui.
              </div>
            ) : (
              transcript.map((line, idx) => (
                <div key={idx} className="transcript-line">
                  {line}
                </div>
              ))
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
