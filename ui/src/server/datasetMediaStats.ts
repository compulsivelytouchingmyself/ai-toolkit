import fsp from 'fs/promises';
import path from 'path';

const IMAGE_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp']);
const VIDEO_EXTENSIONS = new Set(['.mp4', '.avi', '.mov', '.webm', '.mkv', '.wmv', '.m4v', '.flv']);

export type DatasetMediaStats = {
  images: number;
  videos: number;
};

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
