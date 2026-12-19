// Native `.xopp` (Xournal++ GZIP-compressed XML) exporter & importer.

import pako from 'pako';
import type { StrokePoint } from './prediction';

export type CanvasBackground =
  | 'dark_mode'
  | 'white_paper'
  | 'dotted_grid'
  | 'lined_paper'
  | 'graph_grid';

export type StrokeTool = 'pen' | 'highlighter';

export interface ExportStroke {
  tool: StrokeTool;
  colorHex: string;
  baseWidth: number;
  points: StrokePoint[];
}

export interface ImportedXoppDoc {
  background: CanvasBackground;
  strokes: ExportStroke[];
}

function normalizeHexRgba(hex: string, defaultAlpha: string): string {
  const clean = hex.trim().replace(/^#/, '');
  if (clean.length === 3 && /^[0-9a-fA-F]{3}$/.test(clean)) {
    const c = clean.toLowerCase();
    return `#${c[0]}${c[0]}${c[1]}${c[1]}${c[2]}${c[2]}${defaultAlpha}`;
  }
  if (clean.length === 6 && /^[0-9a-fA-F]{6}$/.test(clean)) {
    return `#${clean.toLowerCase()}${defaultAlpha}`;
  }
  if (clean.length === 8 && /^[0-9a-fA-F]{8}$/.test(clean)) {
    return `#${clean.toLowerCase()}`;
  }
  return `#111827${defaultAlpha}`;
}

export function buildXoppXml(strokes: ExportStroke[], bg: CanvasBackground): string {
  let minX = 0.0;
  let minY = 0.0;
  let maxX = 595.276; // A4 width in pt
  let maxY = 841.89; // A4 height in pt

  for (const s of strokes) {
    for (const p of s.points) {
      if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
      minX = Math.min(minX, p.x - 32.0);
      minY = Math.min(minY, p.y - 32.0);
      maxX = Math.max(maxX, p.x + 32.0);
      maxY = Math.max(maxY, p.y + 32.0);
    }
  }

  const pageW = Math.max(595.276, maxX - minX);
  const pageH = Math.max(841.89, maxY - minY);

  let bgStyle = 'plain';
  let bgColor = '#ffffffff';
  switch (bg) {
    case 'dark_mode':
      bgStyle = 'plain';
      bgColor = '#111318ff';
      break;
    case 'white_paper':
      bgStyle = 'plain';
      bgColor = '#ffffffff';
      break;
    case 'dotted_grid':
      bgStyle = 'dotted';
      bgColor = '#fcfbf7ff';
      break;
    case 'lined_paper':
      bgStyle = 'lined';
      bgColor = '#faf9f5ff';
      break;
    case 'graph_grid':
      bgStyle = 'graph';
      bgColor = '#fcfbf7ff';
      break;
  }

  const lines: string[] = [
    '<?xml version="1.0" standalone="no"?>',
    '<xournal creator="caligraph-rs 0.1.0" fileversion="4">',
    '<title>caligraph-rs note</title>',
    `<page width="${pageW.toFixed(2)}" height="${pageH.toFixed(2)}">`,
    `<background type="solid" color="${bgColor}" style="${bgStyle}"/>`,
    '<layer>',
  ];

  for (const s of strokes) {
    const validPts = s.points.filter(
      (p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.pressure),
    );
    if (validPts.length === 0) continue;
    const alphaHex = s.tool === 'pen' ? 'ff' : '66';
    const colorRgba = normalizeHexRgba(s.colorHex, alphaHex);
    const toolAttr = s.tool === 'pen' ? 'pen' : 'highlighter';
    const widthScale = s.tool === 'pen' ? 1.0 : 3.8;
    const widths = validPts
      .map((p) => Math.max(0.5, s.baseWidth * widthScale * p.pressure).toFixed(2))
      .join(' ');
    const coords = validPts
      .map((p) => `${(p.x - minX).toFixed(2)} ${(p.y - minY).toFixed(2)}`)
      .join(' ');
    lines.push(
      `<stroke tool="${toolAttr}" ts="0" fn="" color="${colorRgba}" width="${widths}">${coords}</stroke>`,
    );
  }

  lines.push('</layer>', '</page>', '</xournal>', '');
  return lines.join('\n');
}

export function encodeXoppGzip(strokes: ExportStroke[], bg: CanvasBackground): Uint8Array {
  const xml = buildXoppXml(strokes, bg);
  return pako.gzip(new TextEncoder().encode(xml));
}

export function decodeXoppBytes(bytes: Uint8Array): string {
  if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    return new TextDecoder('utf-8').decode(pako.ungzip(bytes));
  }
  return new TextDecoder('utf-8').decode(bytes);
}

function extractAttr(attrs: string, key: string): string | null {
  for (const quote of ['"', "'"]) {
    const needle = `${key}=${quote}`;
    let offset = 0;
    while (offset < attrs.length) {
      const pos = attrs.indexOf(needle, offset);
      if (pos === -1) break;
      const hasBoundary = pos === 0 || /\s/.test(attrs[pos - 1]);
      if (hasBoundary) {
        const restStart = pos + needle.length;
        const end = attrs.indexOf(quote, restStart);
        if (end !== -1) {
          return attrs.slice(restStart, end);
        }
      }
      offset = pos + 1;
    }
  }
  return null;
}

function mapXoppColor(raw: string | null): string {
  if (!raw) return '#18181b';
  const c = raw.trim().toLowerCase();
  const named: Record<string, string> = {
    black: '#18181b',
    blue: '#2563eb',
    red: '#dc2626',
    green: '#16a34a',
    gray: '#64748b',
    lightblue: '#38bdf8',
    lightgreen: '#4ade80',
    magenta: '#ec4899',
    orange: '#f97316',
    yellow: '#facc15',
    white: '#f4f4f5',
  };
  if (named[c]) return named[c];
  if (/^#[0-9a-f]{3}$/.test(c)) {
    return `#${c[1]}${c[1]}${c[2]}${c[2]}${c[3]}${c[3]}`;
  }
  if (/^#[0-9a-f]{6}([0-9a-f]{2})?$/.test(c)) {
    return c.slice(0, 7);
  }
  return '#18181b';
}

export function parseXoppXml(xml: string): ImportedXoppDoc {
  let bg: CanvasBackground = 'white_paper';
  const bgPos = xml.indexOf('<background');
  if (bgPos !== -1) {
    const end = xml.indexOf('>', bgPos);
    if (end !== -1) {
      const attrs = xml.slice(bgPos, end);
      const style = (extractAttr(attrs, 'style') ?? '').toLowerCase();
      const color = (extractAttr(attrs, 'color') ?? '').toLowerCase();
      if (color.startsWith('#0') || color.startsWith('#1') || color === 'black') {
        bg = 'dark_mode';
      } else if (style === 'dotted') {
        bg = 'dotted_grid';
      } else if (style === 'lined' || style === 'ruled') {
        bg = 'lined_paper';
      } else if (style === 'graph') {
        bg = 'graph_grid';
      }
    }
  }

  const strokes: ExportStroke[] = [];
  let cursor = 0;
  while (cursor < xml.length) {
    const tagStart = xml.indexOf('<stroke', cursor);
    if (tagStart === -1) break;
    const gt = xml.indexOf('>', tagStart);
    if (gt === -1) break;
    const attrs = xml.slice(tagStart + 7, gt);
    const bodyStart = gt + 1;
    const closeIdx = xml.indexOf('</stroke>', bodyStart);
    if (closeIdx === -1) break;
    const body = xml.slice(bodyStart, closeIdx);
    cursor = closeIdx + 9;

    const toolAttr = (extractAttr(attrs, 'tool') ?? 'pen').toLowerCase();
    const tool: StrokeTool = toolAttr === 'highlighter' ? 'highlighter' : 'pen';
    const colorHex = mapXoppColor(extractAttr(attrs, 'color'));
    const widthTokens = (extractAttr(attrs, 'width') ?? '2.4').trim().split(/\s+/);
    const widths: number[] = [];
    for (const tok of widthTokens) {
      const w = parseFloat(tok);
      if (Number.isFinite(w) && w > 0) widths.push(w);
    }
    const peakW = widths.length > 0 ? Math.max(...widths) : 2.4;
    const nomW = widths.length > 0 ? widths[0] : peakW;
    const baseWidth =
      tool === 'highlighter'
        ? Math.max(2.0, peakW / 3.8)
        : Math.min(6.0, Math.max(1.5, peakW));

    const rawTokens = body.trim().split(/\s+/);
    if (rawTokens.length < 4) continue;
    const points: StrokePoint[] = [];
    for (let i = 0; i + 1 < rawTokens.length; i += 2) {
      const x = parseFloat(rawTokens[i]);
      const y = parseFloat(rawTokens[i + 1]);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      const pIdx = points.length;
      const wSample = pIdx < widths.length ? widths[pIdx] : nomW;
      const denom = Math.max(0.5, baseWidth * (tool === 'highlighter' ? 3.8 : 1.0));
      const pressure = Math.min(1.0, Math.max(0.2, wSample / denom));
      points.push({ x, y, pressure, t_s: pIdx * 0.008 });
    }
    if (points.length >= 2) {
      strokes.push({ tool, colorHex, baseWidth, points });
    }
  }

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const s of strokes) {
    for (const p of s.points) {
      minX = Math.min(minX, p.x);
      minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x);
      maxY = Math.max(maxY, p.y);
    }
  }
  if (Number.isFinite(minX)) {
    const cx = 0.5 * (minX + maxX);
    const cy = 0.5 * (minY + maxY);
    for (const s of strokes) {
      for (const p of s.points) {
        p.x -= cx;
        p.y -= cy;
      }
    }
  }

  return { background: bg, strokes };
}

export function importXoppGzip(bytes: Uint8Array): ImportedXoppDoc {
  const xml = decodeXoppBytes(bytes);
  return parseXoppXml(xml);
}
