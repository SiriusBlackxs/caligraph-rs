import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = 3000;
const HOST = '0.0.0.0';
const GEMINI_MODEL = process.env.CALIGRAPH_GEMINI_MODEL || 'gemini-helium';

interface StrokeDto {
  id: number;
  points: Array<[number, number, number]>;
}

interface AnalyzeRequest {
  protocol?: string;
  cluster_id?: number;
  strength?: string;
  strokes?: StrokeDto[];
}

function strokeBounds(pts: Array<[number, number, number]>): [number, number, number, number] {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of pts) {
    if (p[0] < minX) minX = p[0];
    if (p[1] < minY) minY = p[1];
    if (p[0] > maxX) maxX = p[0];
    if (p[1] > maxY) maxY = p[1];
  }
  return [minX, minY, maxX, maxY];
}

const ai = process.env.GEMINI_API_KEY
  ? new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    })
  : null;

async function startServer(): Promise<void> {
  const app = express();
  app.use(express.json({ limit: '2mb' }));

  // Ports ai-daemon/gemini_socket_bridge.py to a server-side HTTP endpoint
  app.post('/api/ai/analyze', async (req, res) => {
    const payload = (req.body ?? {}) as AnalyzeRequest;
    const strokes = Array.isArray(payload.strokes) ? payload.strokes.slice(0, 40) : [];
    const clusterId = Number.isFinite(payload.cluster_id) ? Number(payload.cluster_id) : 0;

    if (!ai) {
      res.status(503).json({
        error: 'GEMINI_API_KEY is not configured on the server.',
        cluster_id: clusterId,
      });
      return;
    }

    if (strokes.length === 0) {
      res.json({
        cluster_id: clusterId,
        recognized_text: null,
        latex: null,
        confidence: 0,
        stroke_corrections: [],
      });
      return;
    }

    const summary = strokes
      .filter((st) => Array.isArray(st.points) && st.points.length > 0)
      .map((st) => {
        const [x0, y0, x1, y1] = strokeBounds(st.points);
        return {
          id: st.id,
          min_x: Math.round(x0 * 10) / 10,
          min_y: Math.round(y0 * 10) / 10,
          max_x: Math.round(x1 * 10) / 10,
          max_y: Math.round(y1 * 10) / 10,
          points: st.points
            .slice(0, 20)
            .map((p) => [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10]),
        };
      });

    const prompt =
      'Analyze these handwritten strokes (ids + sampled coordinates). ' +
      'Infer recognized_text and per-stroke semantic corrections.\n' +
      JSON.stringify(summary);

    try {
      const interaction = await ai.interactions.create({
        model: GEMINI_MODEL,
        input: prompt,
        store: false,
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',
            properties: {
              recognized_text: { type: 'string' },
              stroke_corrections: {
                type: 'array',
                items: {
                  type: 'object',
                  properties: {
                    id: { type: 'integer' },
                    glyph: { type: 'string' },
                    role: {
                      type: 'string',
                      enum: [
                        'x_height',
                        'ascender',
                        'descender',
                        'cap',
                        'operator',
                        'accent_dot',
                        'diagram',
                      ],
                    },
                    oversized_or_misplaced: { type: 'boolean' },
                    target_height_ratio: { type: 'number' },
                  },
                  required: [
                    'id',
                    'glyph',
                    'role',
                    'oversized_or_misplaced',
                    'target_height_ratio',
                  ],
                },
              },
            },
            required: ['recognized_text', 'stroke_corrections'],
          },
        },
      });

      const rawText = interaction.output_text?.trim();
      if (!rawText) {
        res.status(502).json({ error: 'Empty response from Gemini API.' });
        return;
      }
      const parsed = JSON.parse(rawText) as {
        recognized_text?: string;
        stroke_corrections?: unknown[];
      };

      res.json({
        cluster_id: clusterId,
        recognized_text: parsed.recognized_text ?? null,
        latex: null,
        confidence: 0.92,
        stroke_corrections: Array.isArray(parsed.stroke_corrections)
          ? parsed.stroke_corrections
          : [],
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Gemini request failed';
      res.status(502).json({ error: message, cluster_id: clusterId });
    }
  });

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, allowedHosts: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, HOST, () => {
    console.log(`[caligraph-rs] Server listening on http://${HOST}:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('[caligraph-rs] Failed to start server:', err);
  process.exit(1);
});
