import { afterEach, expect, it, vi } from 'vitest';
import { download, DownloadError } from '../../src/util/download';

const files = [
  { path: 'a.wasm', bytes: 3 },
  { path: 'b.bin', bytes: 1 },
];

function serve(respond: (url: string) => Response): void {
  vi.stubGlobal('window', { location: { href: 'https://strand.test/' } });
  vi.stubGlobal('fetch', (url: string) => Promise.resolve(respond(url)));
}

afterEach(() => vi.unstubAllGlobals());

it('reports progress and returns a readable URL for each file', async () => {
  serve((url) => new Response(url.endsWith('a.wasm') ? 'abc' : 'd'));
  const progress: number[] = [];
  const urls = await download(files, (fraction) => progress.push(fraction));
  expect(progress.at(-1)).toBe(1);
  expect([...progress].sort()).toEqual(progress);
  vi.unstubAllGlobals();
  const wasm = await fetch(urls.get('a.wasm') ?? '');
  expect(wasm.headers.get('content-type')).toBe('application/wasm');
  expect(await wasm.text()).toBe('abc');
});

it('says the download stopped when a file is missing', async () => {
  serve(() => new Response('gone', { status: 404 }));
  await expect(download(files, () => {})).rejects.toBeInstanceOf(DownloadError);
});
