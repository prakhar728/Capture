/**
 * Integration + safety test for the FPM enroll fork. Run with a local FPM up:
 *   FPM_TEST_URL=http://127.0.0.1:8099 FPM_TEST_TOKEN=tok-test \
 *   FPM_FIX=/abs/path/to/FPM/tests/fixtures/speakers \
 *   npx tsx src/services/fpm-enroll-client.test.ts
 *
 * Validates: the bot's ACTUAL FpmEnrollClient multipart is accepted by FPM (enroll ->
 * created/updated), the enrolled voiceprint is visible + recognized over real HTTP, and the
 * client never throws (the "must not break transcription" guarantee). Not run in CI (needs FPM).
 */
import { readFileSync } from 'fs';
import { FpmEnrollClient } from './fpm-enroll-client';
import { float32ToWav } from './wav';

const URL = process.env.FPM_TEST_URL || 'http://127.0.0.1:8099';
const TOKEN = process.env.FPM_TEST_TOKEN || 'tok-test';
const FIX = process.env.FPM_FIX || '';
const WS = 'ws-test';

let failures = 0;
function check(name: string, cond: boolean, detail = '') {
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? ' — ' + detail : ''}`);
  if (!cond) failures++;
}

/** Parse a 16k mono 16-bit PCM WAV fixture into Float32Array. */
function wavToFloat32(path: string): Float32Array {
  const buf = readFileSync(path);
  const pcm = buf.subarray(44); // skip RIFF header
  const n = Math.floor(pcm.length / 2);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = pcm.readInt16LE(i * 2) / 32768;
  return out;
}

async function postFile(endpoint: string, floatBuf: Float32Array): Promise<any> {
  const wav = float32ToWav(floatBuf, 16000);
  const boundary = `----T${Date.now().toString(36)}`;
  const parts: Buffer[] = [];
  parts.push(Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n`));
  parts.push(wav); parts.push(Buffer.from('\r\n'));
  parts.push(Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="workspace"\r\n\r\n${WS}\r\n`));
  parts.push(Buffer.from(`--${boundary}--\r\n`));
  const r = await fetch(`${URL}${endpoint}`, {
    method: 'POST',
    headers: { 'Content-Type': `multipart/form-data; boundary=${boundary}`, 'Authorization': `Bearer ${TOKEN}` },
    body: Buffer.concat(parts),
  });
  return r.json();
}

async function voiceprints(): Promise<any> {
  const r = await fetch(`${URL}/v1/voiceprints/${WS}`, { headers: { 'Authorization': `Bearer ${TOKEN}` } });
  return r.json();
}

async function main() {
  // ── wav.ts header sanity ──
  const wav = float32ToWav(new Float32Array(16000), 16000);
  check('wav RIFF/WAVE header', wav.toString('ascii', 0, 4) === 'RIFF' && wav.toString('ascii', 8, 12) === 'WAVE');
  check('wav sample rate = 16000', wav.readUInt32LE(24) === 16000);

  if (!FIX) { console.log('SKIP integration (set FPM_FIX)'); return; }
  const A1 = wavToFloat32(`${FIX}/spkA_1.wav`);
  const A2 = wavToFloat32(`${FIX}/spkA_2.wav`);
  const B1 = wavToFloat32(`${FIX}/spkB_1.wav`);

  const client = new FpmEnrollClient({ url: URL, token: TOKEN, workspace: WS });

  // ── T1: enroll via the REAL client → visible → recognized ──
  await client.enroll(A1, 'Alice');         // fire-and-forget; verify via /v1/voiceprints
  let vp = await voiceprints();
  check('enroll landed (Alice listed)', vp.count === 1 && vp.voiceprints?.[0]?.name === 'Alice', JSON.stringify(vp.voiceprints?.[0] || {}));

  const idA = await postFile('/v1/identify', A2);   // held-out same-speaker clip
  check('identify recognizes Alice', idA.decision === 'MATCH' && idA.name === 'Alice', `decision=${idA.decision} name=${idA.name} conf=${idA.confidence}`);

  const idB = await postFile('/v1/identify', B1);   // stranger
  check('identify rejects stranger', idB.decision === 'UNKNOWN' && idB.name === null, `decision=${idB.decision}`);

  // ── T2: client never throws (fire-and-forget safety) ──
  let threw = false;
  try { await new FpmEnrollClient({ url: 'http://127.0.0.1:1', token: 'x', workspace: WS }).enroll(A1, 'X'); }
  catch { threw = true; }
  check('enroll swallows dead-host error (no throw)', !threw);

  threw = false;
  try { await new FpmEnrollClient({ url: URL, token: 'bad-token', workspace: WS }).enroll(A1, 'X'); }
  catch { threw = true; }
  check('enroll swallows 401 (no throw)', !threw);

  console.log(failures === 0 ? '\nALL PASS' : `\n${failures} FAILED`);
  process.exit(failures === 0 ? 0 : 1);
}

main();
