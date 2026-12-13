// Claude backend for the director, through the official Anthropic SDK.
// The SDK is loaded on first use, so the engine bundle stays small for people who don't use AI.
import type { ChatTurn, SceneModel } from './director.ts';

export const CLAUDE_MODELS = ['claude-opus-5-5', 'claude-sonnet-5-5', 'claude-haiku-5-5'] as const;

export class ModelError extends Error {}

export interface ClaudeOptions {
  apiKey: string;
  model?: string;
  effort?: 'low' | 'medium' | 'high' | 'xhigh' | 'max';
}

export class ClaudeModel implements SceneModel {
  readonly label: string;
  private opts: ClaudeOptions;

  constructor(opts: ClaudeOptions) {
    this.opts = opts;
    this.label = opts.model ?? 'claude-opus-5-5';
  }

  async complete(system: string, turns: ChatTurn[], opts: { signal?: AbortSignal; onText?: (delta: string) => void }): Promise<string> {
    const { default: Anthropic } = await import('@anthropic-ai/sdk');
    // The key lives in this browser only (PCE Studio is a local tool). Never ship a page that
    // embeds a key: for a hosted editor, put the call behind your own server.
    const client = new Anthropic({ apiKey: this.opts.apiKey, dangerouslyAllowBrowser: true });
    try {
      const stream = client.beta.messages.stream(
        {
          model: this.label,
          max_tokens: 64000,
          // Thinking is adaptive by default; effort is set explicitly (Opus 5.5 defaults to medium).
          output_config: { effort: this.opts.effort ?? 'medium' },
          // If a safety classifier declines, the API retries on a suitable fallback model.
          betas: ['server-side-fallback-2026-07-01'],
          fallbacks: 'default',
          // The system prompt is long and identical on every call: cache it.
          system: [{ type: 'text', text: system, cache_control: { type: 'ephemeral' } }],
          messages: turns.map((t) => ({
            role: t.role,
            content: typeof t.content === 'string' ? t.content : t.content.map((p) => p.type === 'text'
              ? { type: 'text' as const, text: p.text }
              : { type: 'image' as const, source: { type: 'base64' as const, media_type: p.mediaType, data: p.data } }),
          })),
        },
        { signal: opts.signal },
      );
      if (opts.onText) stream.on('text', opts.onText);
      const msg = await stream.finalMessage();
      if (msg.stop_reason === 'refusal') {
        const why = msg.stop_details?.explanation;
        throw new ModelError(`The model declined this request${why ? `: ${why}` : '.'}`);
      }
      if (msg.stop_reason === 'max_tokens') throw new ModelError('The answer was cut off (max_tokens). Try a simpler request.');
      return msg.content.flatMap((b) => (b.type === 'text' ? [b.text] : [])).join('');
    } catch (e) {
      if (e instanceof ModelError) throw e;
      if (e instanceof Anthropic.AuthenticationError) throw new ModelError('Invalid API key.');
      if (e instanceof Anthropic.PermissionDeniedError) throw new ModelError(`This key has no access to ${this.label}.`);
      if (e instanceof Anthropic.NotFoundError) throw new ModelError(`Model ${this.label} was not found.`);
      if (e instanceof Anthropic.RateLimitError) throw new ModelError('Rate limited: wait a moment and try again.');
      if (e instanceof Anthropic.APIUserAbortError) throw new ModelError('Cancelled.');
      if (e instanceof Anthropic.APIConnectionError) throw new ModelError('Could not reach the API (network).');
      if (e instanceof Anthropic.APIError) throw new ModelError(`API error ${e.status}: ${e.message}`);
      throw e;
    }
  }
}
