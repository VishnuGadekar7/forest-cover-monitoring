"use client";

import { fromArrayBuffer } from "geotiff";

/**
 * Compute the p-th percentile of a Float32Array (nearest-rank).
 */
function percentile(values: Float32Array, p: number): number {
  const sorted = Array.from(values).sort((a, b) => a - b);
  const idx = Math.min(Math.ceil((p / 100) * sorted.length) - 1, sorted.length - 1);
  return sorted[Math.max(idx, 0)];
}

/**
 * Normalize a uint16 reflectance*10000 tile to an 8-bit RGB canvas,
 * mirroring the backend's prep_for_pil (p98 stretch + gamma).
 * Returns a data URL the browser can render (never black).
 */
async function decodeTiffPreview(arrayBuffer: ArrayBuffer): Promise<string> {
  const tiff = await fromArrayBuffer(arrayBuffer);
  const image = await tiff.getImage();
  const width = image.getWidth();
  const height = image.getHeight();
  const rasters = await image.readRasters();
  // Band order written by our downloader: Red, Green, Blue, NIR
  const r = rasters[0];
  const g = rasters[1];
  const b = rasters[2];
  const n = width * height;

  const all = new Float32Array(n * 3);
  let k = 0;
  for (let i = 0; i < n; i++) {
    all[k++] = +r[i];
    all[k++] = +g[i];
    all[k++] = +b[i];
  }
  const vmax = percentile(all, 98) || 1;

  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext("2d")!;
  const imgData = ctx.createImageData(width, height);
  const data = imgData.data;
  k = 0;
  let d = 0;
  for (let i = 0; i < n; i++) {
    const rv = Math.pow(Math.min(Math.max(+r[i] / vmax, 0), 1), 1 / 1.2) * 255;
    const gv = Math.pow(Math.min(Math.max(+g[i] / vmax, 0), 1), 1 / 1.2) * 255;
    const bv = Math.pow(Math.min(Math.max(+b[i] / vmax, 0), 1), 1 / 1.2) * 255;
    data[d++] = rv;
    data[d++] = gv;
    data[d++] = bv;
    data[d++] = 255;
    k += 3;
  }
  ctx.putImageData(imgData, 0, 0);
  const blob = await canvas.convertToBlob({ type: "image/png" });
  return URL.createObjectURL(blob);
}

/**
 * Decode a browser-native image (PNG/JPG) to an 8-bit canvas data URL.
 */
function decodeStandardPreview(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const canvas = new OffscreenCanvas(img.width, img.height);
      const ctx = canvas.getContext("2d")!;
      ctx.drawImage(img, 0, 0);
      canvas
        .convertToBlob({ type: "image/png" })
        .then((blob) => resolve(URL.createObjectURL(blob)))
        .catch(reject);
    };
    img.onerror = reject;
    img.src = URL.createObjectURL(file);
  });
}

/**
 * Produce a viewable 8-bit preview data URL for any uploaded image,
 * including 16-bit GeoTIFFs (which browsers cannot render natively).
 */
export async function getImagePreview(file: File): Promise<string> {
  const name = file.name.toLowerCase();
  if (name.endsWith(".tif") || name.endsWith(".tiff")) {
    const ab = await file.arrayBuffer();
    return decodeTiffPreview(ab);
  }
  return decodeStandardPreview(file);
}
