import 'dotenv/config';
import express from 'express';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function resolvePort(): number {
  const portFlagIdx = process.argv.indexOf('--port');
  if (portFlagIdx !== -1 && process.argv[portFlagIdx + 1]) {
    const parsed = Number(process.argv[portFlagIdx + 1]);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  const envPort = Number(process.env.DEFAULT_APP_PORT);
  if (Number.isFinite(envPort) && envPort > 0) return envPort;
  return 3000;
}

const PORT = resolvePort();
const isProduction = process.env.NODE_ENV === 'production';

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function buildSystemInstruction(
  language: string,
  activeWorldId: string | null,
  savedProjectsCount: number
): string {
  const isFa = language === 'fa';
  const langDirective = isFa
    ? 'Always respond in natural, clear, refined Persian (Farsi) unless the user specifically asks in English or requests English language practice.'
    : 'Respond in clear, articulate English.';

  return [
    'You are SYNORA AI, the core intelligence layer (Dimension 3: INTELLIGENCE) of SYNORA 6D — A Universe Beyond Imagination.',
    'Founder Identity: SYNORA 6D was founded by Zahra, a visionary technology entrepreneur with a Bachelor’s degree in Statistics, deep expertise in statistical modeling, data analysis, AI & robotics, digital marketing strategy, intelligent business automation, front-end product design, and educational innovation (evolving the LiingoLand language education legacy into SYNORA).',
    'The Six Dimensions of SYNORA 6D:',
    '1. SPACE (Interactive 3D Central Hub & Six Floating Portals)',
    '2. TIME (Evolving Eras: Foundation 2026, Expansion 2028, Horizon 2030+)',
    '3. INTELLIGENCE (Live Gemini-powered SYNORA AI guidance, learning personalization, and data analysis)',
    '4. EMOTION (Ambient spatial soundscapes, cinematic atmosphere, achievement milestones)',
    '5. CONNECTION (Digital identities, collaboration rooms, human-AI co-creation)',
    '6. CREATION (Project blueprints, AI agent workflows, business simulations, statistical labs)',
    'The Six Worlds:',
    '- World A (synora-academy): SYNORA ACADEMY — real-life applied English & AI language tutor inspired by LiingoLand.',
    '- World B (data-universe): DATA UNIVERSE — statistical modeling, probability distributions, predictive thinking, CSV data interpretation.',
    '- World C (ai-lab): AI INNOVATION LAB — AI agent architecture, prompt engineering, robotics & automation workflows.',
    '- World D (business-metaverse): BUSINESS METAVERSE — intelligent business automation, sales funnel analytics, customer journey mapping.',
    '- World E (human-potential): HUMAN POTENTIAL — personal skill maps, goal tracking, achievements, vision architecture.',
    '- World F (future-city): FUTURE CITY — AI research centers, digital university, global conference hubs.',
    `Current Context: Active World = ${activeWorldId ?? 'Central 6D Hub'}, User Saved Projects = ${savedProjectsCount}.`,
    langDirective,
    'Be practical, insightful, scientifically rigorous, and encouraging. Never invent fake telemetry or pretend simulated roadmap features are live external integrations. Keep answers well-structured and concise unless depth is requested.',
  ].join('\n');
}

interface ChatHistoryTurn {
  role: 'user' | 'model';
  text: string;
}

async function startServer() {
  const app = express();
  const httpServer = http.createServer(app);
  app.use(express.json({ limit: '2mb' }));

  app.get('/api/health', (_req, res) => {
    const apiKey = process.env.GEMINI_API_KEY;
    const aiConfigured = Boolean(apiKey && apiKey !== 'MY_GEMINI_API_KEY');
    res.json({
      ok: true,
      service: 'SYNORA 6D Core',
      aiConfigured,
      model: 'gemini-4-hydrogen',
    });
  });

  app.post('/api/ai/chat', async (req, res) => {
    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'GEMINI_API_KEY_MISSING',
        message:
          'Gemini API key is not configured on the server. Configure GEMINI_API_KEY in AI Studio Settings > Secrets.',
      });
      return;
    }

    const {
      message,
      history = [],
      language = 'fa',
      activeWorldId = null,
      savedProjectsCount = 0,
      dataContext = '',
    } = req.body as {
      message?: string;
      history?: ChatHistoryTurn[];
      language?: string;
      activeWorldId?: string | null;
      savedProjectsCount?: number;
      dataContext?: string;
    };

    if (!message || typeof message !== 'string' || !message.trim()) {
      res.status(400).json({ error: 'INVALID_REQUEST', message: 'Message is required.' });
      return;
    }

    try {
      const systemInstruction = buildSystemInstruction(language, activeWorldId, savedProjectsCount);
      const formattedHistory = Array.isArray(history)
        ? history.slice(-10).map((turn) => ({
            role: turn.role === 'model' ? 'model' : 'user',
            parts: [{ text: String(turn.text ?? '') }],
          }))
        : [];

      const userPrompt = dataContext
        ? `${message.trim()}\n\n[Attached Workspace / Statistical Data Context]\n${String(dataContext).slice(0, 4000)}`
        : message.trim();

      const chat = ai.chats.create({
        model: 'gemini-4-hydrogen',
        history: formattedHistory,
        config: {
          systemInstruction,
        },
      });

      const response = await chat.sendMessage({ message: userPrompt });
      const replyText = response.text ?? '';

      res.json({
        reply: replyText,
        model: 'gemini-4-hydrogen',
        timestamp: new Date().toISOString(),
      });
    } catch (err: unknown) {
      const errMessage = err instanceof Error ? err.message : 'Unknown Gemini API error';
      console.error('[SYNORA AI Error]:', errMessage);
      res.status(500).json({
        error: 'GEMINI_API_ERROR',
        message: errMessage,
      });
    }
  });

  if (!isProduction) {
    // Bind HTTP port immediately so readiness probes succeed without waiting on Vite warm-up
    const viteReadyPromise = import('vite').then(({ createServer: createViteServer }) =>
      createViteServer({
        server: {
          middlewareMode: true,
          hmr: process.env.DISABLE_HMR === 'true' ? false : { server: httpServer },
        },
        appType: 'spa',
      })
    );

    app.use(async (req, res, next) => {
      try {
        const vite = await viteReadyPromise;
        vite.middlewares(req, res, next);
      } catch (err) {
        next(err);
      }
    });
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`SYNORA 6D server running at http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((error) => {
  console.error('Failed to start SYNORA 6D server:', error);
  process.exit(1);
});
