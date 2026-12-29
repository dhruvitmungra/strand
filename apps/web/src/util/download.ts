import { asset } from './asset';

export interface DownloadFile {
  /** Path under `public/`, query included. */
  path: string;
  /** Size once unpacked, which is what the browser counts as it reads. */
  bytes: number;
}

export class DownloadError extends Error {
  constructor() {
    super('The download stopped. Check your connection, then try again.');
    this.name = 'DownloadError';
  }
}

async function fetchBlob(path: string, onBytes: (count: number) => void): Promise<Blob> {
  try {
    const res = await fetch(asset(path));
    if (!res.ok || !res.body) throw new DownloadError();
    const chunks: Uint8Array<ArrayBuffer>[] = [];
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      onBytes(value.byteLength);
    }
    // Browsers compile WebAssembly while reading it only if the type is right.
    const type = path.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream';
    return new Blob(chunks, { type });
  } catch {
    throw new DownloadError();
  }
}

/** Fetches files side by side and reports overall progress from 0 to 1. */
export async function download(
  files: readonly DownloadFile[],
  onProgress: (fraction: number) => void,
): Promise<Map<string, string>> {
  const total = files.reduce((sum, file) => sum + file.bytes, 0);
  let loaded = 0;
  const blobs = await Promise.all(
    files.map(({ path }) =>
      fetchBlob(path, (count) => {
        loaded += count;
        onProgress(Math.min(1, loaded / total));
      }),
    ),
  );
  return new Map(files.map(({ path }, i) => [path, URL.createObjectURL(blobs[i] as Blob)]));
}
