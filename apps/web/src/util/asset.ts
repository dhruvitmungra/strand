/** Absolute URL of a file in `public/`, correct under any base path. */
export const asset = (path: string): string =>
  new URL(`${import.meta.env.BASE_URL}${path}`, window.location.href).href;
