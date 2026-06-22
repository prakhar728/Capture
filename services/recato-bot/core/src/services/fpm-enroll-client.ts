import { log } from '../utils';
import { float32ToWav } from './wav';

export interface FpmEnrollClientConfig {
  /** Base URL of FPM, e.g. "http://fpm:8085" (")/v1/enroll" appended if absent) */
  url: string;
  /** Bearer token; must carry the FPM "enroll" scope */
  token?: string;
  /** Workspace id for FPM voiceprint scoping */
  workspace: string;
  /** Sample rate of input audio. Default: 16000 */
  sampleRate?: number;
}

/**
 * Fire-and-forget client that teaches FPM a speaker's voiceprint via POST /v1/enroll.
 *
 * Used on the gmeet path: each per-speaker audio segment (already attributed to a roster
 * name by the bot) is teed here alongside transcription, so FPM builds a fingerprint of the
 * known participant. This is ADDITIVE — every failure is logged and swallowed; it must never
 * affect transcription or the meeting. FPM identity here is "learn only" (no recognition;
 * the roster already names people in gmeet).
 */
export class FpmEnrollClient {
  private url: string;
  private token: string | undefined;
  private workspace: string;
  private sampleRate: number;

  constructor(config: FpmEnrollClientConfig) {
    this.url = config.url.replace(/\/+$/, '');
    if (!this.url.endsWith('/v1/enroll')) {
      this.url += '/v1/enroll';
    }
    this.token = config.token;
    this.workspace = config.workspace;
    this.sampleRate = config.sampleRate ?? 16000;
  }

  /** Enroll one audio segment for `identity`. Never throws (additive/fire-and-forget). */
  async enroll(audioData: Float32Array, identity: string): Promise<void> {
    try {
      const wavBuffer = float32ToWav(audioData, this.sampleRate);
      const boundary = `----FpmBoundary${Date.now().toString(36)}`;
      const parts: Buffer[] = [];

      // File part
      parts.push(Buffer.from(
        `--${boundary}\r\n` +
        `Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n` +
        `Content-Type: audio/wav\r\n\r\n`
      ));
      parts.push(wavBuffer);
      parts.push(Buffer.from('\r\n'));

      // identity part (the roster display name)
      parts.push(Buffer.from(
        `--${boundary}\r\n` +
        `Content-Disposition: form-data; name="identity"\r\n\r\n` +
        `${identity}\r\n`
      ));

      // workspace part
      parts.push(Buffer.from(
        `--${boundary}\r\n` +
        `Content-Disposition: form-data; name="workspace"\r\n\r\n` +
        `${this.workspace}\r\n`
      ));

      parts.push(Buffer.from(`--${boundary}--\r\n`));
      const body = Buffer.concat(parts);

      const headers: Record<string, string> = {
        'Content-Type': `multipart/form-data; boundary=${boundary}`,
      };
      if (this.token) {
        headers['Authorization'] = `Bearer ${this.token}`;
      }

      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 15000);
      try {
        const response = await fetch(this.url, {
          method: 'POST',
          headers,
          body,
          signal: controller.signal,
        });
        if (!response.ok) {
          const errText = await response.text().catch(() => '');
          log(`[FpmEnroll] enroll HTTP ${response.status} for "${identity}" (swallowed): ${errText.slice(0, 200)}`);
          return;
        }
        const data = await response.json().catch(() => ({})) as any;
        log(`[FpmEnroll] ${identity} → voiceprint ${data.voiceprint_id || '?'} (${data.status || '?'})`);
      } finally {
        clearTimeout(timeoutId);
      }
    } catch (err: any) {
      // additive: never let an enroll failure surface into the transcription path
      log(`[FpmEnroll] enroll error for "${identity}" (swallowed): ${err?.message || err}`);
    }
  }
}
