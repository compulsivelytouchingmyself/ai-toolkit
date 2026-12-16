import fsp from 'fs/promises';
import path from 'path';
import { randomUUID } from 'crypto';

const IMAGE_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp']);
const VIDEO_EXTENSIONS = new Set(['.mp4', '.avi', '.mov', '.webm', '.mkv', '.wmv', '.m4v', '.flv']);
const CACHE_FILE_NAME = '.media-count.json';

export type DatasetMediaStats = {
  images: number;
  videos: number;
};

type DatasetMediaStatsCache = DatasetMediaStats & {
  version: 1;
  scannedAt: string;
};

function isValidCount(value: unknown): value is number {
  return Number.isSafeInteger(value) && (value as number) >= 0;
}

export async function readDatasetMediaStats(datasetPath: string): Promise<DatasetMediaStats | null> {
  try {
    const cache = JSON.parse(
      await fsp.readFile(path.join(datasetPath, CACHE_FILE_NAME), 'utf8'),
    ) as Partial<DatasetMediaStatsCache>;
    if (cache.version !== 1 || !isValidCount(cache.images) || !isValidCount(cache.videos)) return null;
    return { images: cache.images, videos: cache.videos };
  } catch {
    return null;
  }
}

export async function writeDatasetMediaStats(datasetPath: string, stats: DatasetMediaStats): Promise<void> {
  const cachePath = path.join(datasetPath, CACHE_FILE_NAME);
  const temporaryPath = path.join(datasetPath, `${CACHE_FILE_NAME}.${randomUUID()}.tmp`);
  const cache: DatasetMediaStatsCache = {
    version: 1,
    images: stats.images,
    videos: stats.videos,
    scannedAt: new Date().toISOString(),
  };

  await fsp.writeFile(temporaryPath, JSON.stringify(cache));
  try {
    await fsp.rename(temporaryPath, cachePath);
  } catch (error: any) {
    if (error?.code !== 'EEXIST' && error?.code !== 'EPERM') throw error;
    await fsp.rm(cachePath, { force: true });
    await fsp.rename(temporaryPath, cachePath);
  } finally {
    await fsp.rm(temporaryPath, { force: true }).catch(() => undefined);
  }
}

export async function countRootDatasetMedia(datasetPath: string): Promise<DatasetMediaStats> {
  const entries = await fsp.readdir(datasetPath, { withFileTypes: true });
  const stats: DatasetMediaStats = { images: 0, videos: 0 };

  for (const entry of entries) {
    let isFile = entry.isFile();
    if (entry.isSymbolicLink()) {
      const target = await fsp.stat(path.join(datasetPath, entry.name)).catch(() => null);
      isFile = !!target?.isFile();
    }
    if (!isFile) continue;

    const extension = path.extname(entry.name).toLowerCase();
    if (IMAGE_EXTENSIONS.has(extension)) stats.images += 1;
    else if (VIDEO_EXTENSIONS.has(extension)) stats.videos += 1;
  }

  return stats;
}

export async function refreshDatasetMediaStats(datasetPath: string): Promise<DatasetMediaStats> {
  const stats = await countRootDatasetMedia(datasetPath);
  await writeDatasetMediaStats(datasetPath, stats);
  return stats;
}
