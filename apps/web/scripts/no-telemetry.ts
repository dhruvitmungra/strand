import type { Plugin } from 'vite';

const SENDER = 'flush(t,e){if(this.error)';
const LOG_HOST = 'odml.pa.googleapis.com';

/**
 * MediaPipe sends usage statistics to Google and has no setting to stop it.
 * They hold no images, but this app promises to send nothing, so the sender is
 * removed at build time. The build fails if a new MediaPipe version changes
 * that code, rather than letting it back in quietly.
 */
export function noTelemetry(): Plugin {
  return {
    name: 'strand-no-telemetry',
    enforce: 'pre',
    // Pre-bundled packages skip transforms, so keep the dev server honest too.
    config: () => ({ optimizeDeps: { exclude: ['@mediapipe/tasks-vision'] } }),
    transform(code, id) {
      if (!id.includes('@mediapipe/tasks-vision')) return null;
      if (code.split(SENDER).length !== 2) {
        this.error('MediaPipe changed its logging code. Update scripts/no-telemetry.ts.');
      }
      return {
        code: code.replace(SENDER, `flush(t,e){this.j=[];t?.();return;if(this.error)`),
        map: null,
      };
    },
    generateBundle(_options, bundle) {
      for (const file of Object.values(bundle)) {
        if (file.type === 'chunk' && file.code.includes(LOG_HOST)) {
          this.error(`${file.fileName} still contains MediaPipe's logging address.`);
        }
      }
    },
  };
}
