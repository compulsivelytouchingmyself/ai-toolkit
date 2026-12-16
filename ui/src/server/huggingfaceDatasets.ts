import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import { pipeline } from 'stream/promises';
import { Readable, Transform } from 'stream';
import { randomUUID } from 'crypto';
import { DatasetZipImportError, datasetNameFromZip, importDatasetZip } from '@/server/datasetZipImport';
import { refreshDatasetMediaStats } from '@/server/datasetMediaStats';

const HF_BASE_URL = 'https://huggingface.co';
const IMAGE_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp']);
const VIDEO_EXTENSIONS = new Set(['.mp4', '.avi', '.mov', '.webm', '.mkv', '.wmv', '.m4v', '.flv']);
const CAPTION_EXTENSIONS = new Set(['.txt', '.json', '.caption']);
const LATENT_SUBDIRS = new Set(['latent', 'latents', '_latent_cache']);
const THUMBNAIL_SUBDIRS = new Set(['thumbnail', 'thumbnails', '.thumbs']);
const ALLOWED_DATASET_SUBDIRS = new Set([...LATENT_SUBDIRS, ...THUMBNAIL_SUBDIRS, 'cache', '.cache', '_controls']);
const IGNORED_FILENAMES = new Set(['.ds_store', 'thumbs.db', '.media-count.json', '.gitattributes']);
const MAX_TREE_PAGES = 50;
const MAX_IMPORT_FILES = 100_000;
const MAX_FILE_BYTES = 100 * 1024 ** 3;
const MAX_TOTAL_BYTES = 500 * 1024 ** 3;

export type HuggingFaceSourceType = 'auto' | 'bucket' | 'dataset';
export type ResolvedHuggingFaceSourceType = 'bucket' | 'dataset';

export type HuggingFaceTreeEntry = {
  type: 'file' | 'directory';
  path: string;
  size: number;
};

export type ScannedHuggingFaceItem =
  | {
      id: string;
      kind: 'zip';
      name: string;
      suggestedDatasetName: string;
      path: string;
      sizeBytes: number;
    }
  | {
      id: string;
      kind: 'dataset';
      name: string;
      suggestedDatasetName: string;
      path: string;
      sizeBytes: number;
      imageCount: number;
      videoCount: number;
      captionCount: number;
      hasLatents: boolean;
      hasThumbnails: boolean;
      fileCount: number;
    };

export type HuggingFaceScanResult = {
  repoId: string;
  sourceType: ResolvedHuggingFaceSourceType;
  totalEntries: number;
  items: ScannedHuggingFaceItem[];
};

export class HuggingFaceImportError extends Error {
  status: number;

  constructor(message: string, status = 400) {
    super(message);
    this.name = 'HuggingFaceImportError';
    this.status = status;
  }
}

export function sanitizeDatasetName(rawName: string): string {
  const name = rawName
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  if (!name) {
    throw new HuggingFaceImportError('Unable to derive a valid dataset name');
  }
  return name;
}

export function parseHuggingFaceTarget(
  input: string,
  requestedType: HuggingFaceSourceType = 'auto',
): { repoId: string; requestedType: HuggingFaceSourceType } {
  const trimmed = input.trim();
  if (!trimmed) {
    throw new HuggingFaceImportError('Enter a Hugging Face username/repo name');
  }

  let inferredType: HuggingFaceSourceType = requestedType;
  let cleaned = trimmed;

  if (/^hf:\/\/buckets\//i.test(cleaned)) {
    cleaned = cleaned.replace(/^hf:\/\/buckets\//i, '');
    if (inferredType === 'auto') inferredType = 'bucket';
  } else if (/^hf:\/\/datasets\//i.test(cleaned)) {
    cleaned = cleaned.replace(/^hf:\/\/datasets\//i, '');
    if (inferredType === 'auto') inferredType = 'dataset';
  } else if (/^https?:\/\/huggingface\.co\//i.test(cleaned)) {
    const url = new URL(cleaned);
    const parts = url.pathname.split('/').filter(Boolean);
    if (parts[0] === 'buckets' && parts.length >= 3) {
      cleaned = `${parts[1]}/${parts[2]}`;
      if (inferredType === 'auto') inferredType = 'bucket';
    } else if (parts[0] === 'datasets' && parts.length >= 3) {
      cleaned = `${parts[1]}/${parts[2]}`;
      if (inferredType === 'auto') inferredType = 'dataset';
    } else if (parts.length >= 2) {
      cleaned = `${parts[0]}/${parts[1]}`;
    } else {
      throw new HuggingFaceImportError('Invalid Hugging Face URL; expected username/repo');
    }
  }

  cleaned = cleaned.replace(/^\/+|\/+$/g, '');
  const segments = cleaned.split('/').filter(Boolean);
  if (segments.length < 2) {
    throw new HuggingFaceImportError('Use the format username/repo (e.g. myuser/my-datasets)');
  }

  const [owner, repo] = segments;
  if (!/^[a-zA-Z0-9._-]+$/.test(owner) || !/^[a-zA-Z0-9._-]+$/.test(repo)) {
    throw new HuggingFaceImportError('Invalid Hugging Face repository name');
  }

  return { repoId: `${owner}/${repo}`, requestedType: inferredType };
}

function authHeaders(hfToken?: string): Record<string, string> {
  const headers: Record<string, string> = { Accept: 'application/json' };
  if (hfToken && hfToken.trim() !== '') {
    headers.Authorization = `Bearer ${hfToken.trim()}`;
  }
  return headers;
}

function parseNextLink(linkHeader: string | null): string | null {
  if (!linkHeader) return null;
  for (const part of linkHeader.split(',')) {
    const match = part.match(/<([^>]+)>\s*;\s*rel="next"/i);
    if (match?.[1]) return match[1];
  }
  return null;
}

function encodeHubPath(filePath: string): string {
  return filePath
    .split('/')
    .filter(Boolean)
    .map(segment => encodeURIComponent(segment))
    .join('/');
}

function buildTreeUrl(repoId: string, sourceType: ResolvedHuggingFaceSourceType): string {
  const [owner, repo] = repoId.split('/');
  if (sourceType === 'bucket') {
    return `${HF_BASE_URL}/api/buckets/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/tree?recursive=true`;
  }
  return `${HF_BASE_URL}/api/datasets/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/tree/main?recursive=true`;
}

export function buildResolveUrl(repoId: string, sourceType: ResolvedHuggingFaceSourceType, filePath: string): string {
  const [owner, repo] = repoId.split('/');
  const encodedPath = encodeHubPath(filePath);
  if (sourceType === 'bucket') {
    return `${HF_BASE_URL}/buckets/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/resolve/${encodedPath}`;
  }
  return `${HF_BASE_URL}/datasets/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/resolve/main/${encodedPath}`;
}

function normalizeHubPath(rawPath: string, allowEmpty = false): string {
  if (rawPath.includes('\\')) {
    throw new HuggingFaceImportError('Invalid Hugging Face file path');
  }
  const normalized = rawPath.replace(/^\/+|\/+$/g, '');
  if (!normalized && allowEmpty) return '';
  const segments = normalized.split('/');
  if (!normalized || segments.some(segment => !segment || segment === '.' || segment === '..')) {
    throw new HuggingFaceImportError('Invalid Hugging Face file path');
  }
  return normalized;
}

async function fetchTree(
  repoId: string,
  sourceType: ResolvedHuggingFaceSourceType,
  hfToken?: string,
): Promise<{ ok: true; entries: HuggingFaceTreeEntry[] } | { ok: false; status: number; message: string }> {
  const entries: HuggingFaceTreeEntry[] = [];
  let nextUrl: string | null = buildTreeUrl(repoId, sourceType);
  let pages = 0;

  while (nextUrl && pages < MAX_TREE_PAGES) {
    pages += 1;
    const response = await fetch(nextUrl, {
      headers: authHeaders(hfToken),
      cache: 'no-store',
    });

    if (!response.ok) {
      const detail = await response.text().catch(() => '');
      return {
        ok: false,
        status: response.status,
        message: detail || response.statusText,
      };
    }

    const payload = (await response.json()) as Array<{
      type?: string;
      path?: string;
      size?: number;
      lfs?: { size?: number };
    }>;

    if (!Array.isArray(payload)) {
      return { ok: false, status: 502, message: 'Unexpected response from Hugging Face tree API' };
    }

    for (const item of payload) {
      if (!item?.path) continue;
      entries.push({
        type: item.type === 'directory' ? 'directory' : 'file',
        path: item.path.replace(/^\/+|\/+$/g, ''),
        size: Number(item.lfs?.size ?? item.size ?? 0) || 0,
      });
    }

    nextUrl = parseNextLink(response.headers.get('link'));
  }

  if (nextUrl) {
    return {
      ok: false,
      status: 413,
      message: `Hugging Face source exceeds the ${MAX_TREE_PAGES.toLocaleString()} page scan limit`,
    };
  }

  return { ok: true, entries };
}

export function detectDatasetsAndZips(repoId: string, entries: HuggingFaceTreeEntry[]): ScannedHuggingFaceItem[] {
  const files = entries.filter(entry => entry.type === 'file');
  const zips: ScannedHuggingFaceItem[] = [];

  type DirStats = {
    directFiles: HuggingFaceTreeEntry[];
    directSubdirs: Set<string>;
  };
  const dirMap = new Map<string, DirStats>();
  const ensureDir = (dir: string): DirStats => {
    let stats = dirMap.get(dir);
    if (!stats) {
      stats = { directFiles: [], directSubdirs: new Set<string>() };
      dirMap.set(dir, stats);
    }
    return stats;
  };

  for (const file of files) {
    if (/\.zip$/i.test(file.path)) {
      const baseName = path.posix.basename(file.path);
      let suggestedDatasetName = 'dataset';
      try {
        suggestedDatasetName = datasetNameFromZip(baseName);
      } catch {
        suggestedDatasetName = sanitizeDatasetName(baseName.replace(/\.zip$/i, '') || 'dataset');
      }
      zips.push({
        id: `zip:${file.path}`,
        kind: 'zip',
        name: baseName,
        suggestedDatasetName,
        path: file.path,
        sizeBytes: file.size,
      });
    }

    const dir = path.posix.dirname(file.path);
    const normalizedDir = dir === '.' ? '' : dir;
    ensureDir(normalizedDir).directFiles.push(file);

    // Register parent -> child directory links for direct subdirectory validation
    const parts = file.path.split('/').filter(Boolean);
    for (let i = 0; i < parts.length - 1; i++) {
      const parent = parts.slice(0, i).join('/');
      ensureDir(parent).directSubdirs.add(parts[i]);
    }
  }

  const datasets: ScannedHuggingFaceItem[] = [];
  const repoShortName = repoId.split('/')[1] || repoId;

  for (const [dirPath, stats] of dirMap.entries()) {
    let imageCount = 0;
    let videoCount = 0;
    let captionCount = 0;
    let directBytes = 0;

    for (const file of stats.directFiles) {
      const baseName = path.posix.basename(file.path).toLowerCase();
      if (IGNORED_FILENAMES.has(baseName)) continue;
      const ext = path.posix.extname(baseName);
      if (IMAGE_EXTENSIONS.has(ext)) {
        imageCount += 1;
        directBytes += file.size;
      } else if (VIDEO_EXTENSIONS.has(ext)) {
        videoCount += 1;
        directBytes += file.size;
      } else if (CAPTION_EXTENSIONS.has(ext)) {
        captionCount += 1;
        directBytes += file.size;
      }
    }

    if (imageCount + videoCount === 0 || captionCount === 0) {
      continue;
    }

    let unexpectedSubdir = false;
    let hasLatents = false;
    let hasThumbnails = false;
    for (const sub of stats.directSubdirs) {
      const lower = sub.toLowerCase();
      if (!ALLOWED_DATASET_SUBDIRS.has(lower)) {
        unexpectedSubdir = true;
        break;
      }
      if (LATENT_SUBDIRS.has(lower)) hasLatents = true;
      if (THUMBNAIL_SUBDIRS.has(lower)) hasThumbnails = true;
    }
    if (unexpectedSubdir) continue;

    const prefix = dirPath ? `${dirPath}/` : '';
    const folderFiles = files.filter(file => {
      if (!file.path.startsWith(prefix)) return false;
      const rel = file.path.slice(prefix.length);
      const base = path.posix.basename(rel).toLowerCase();
      if (IGNORED_FILENAMES.has(base)) return false;
      return true;
    });

    const totalSizeBytes = folderFiles.reduce((sum, file) => sum + file.size, 0) || directBytes;
    const rawName = dirPath ? path.posix.basename(dirPath) : repoShortName;

    datasets.push({
      id: `dataset:${dirPath || '.'}`,
      kind: 'dataset',
      name: dirPath || repoShortName,
      suggestedDatasetName: sanitizeDatasetName(rawName),
      path: dirPath,
      sizeBytes: totalSizeBytes,
      imageCount,
      videoCount,
      captionCount,
      hasLatents,
      hasThumbnails,
      fileCount: folderFiles.length,
    });
  }

  zips.sort((a, b) => a.path.localeCompare(b.path));
  datasets.sort((a, b) => a.path.localeCompare(b.path));

  return [...zips, ...datasets];
}

export async function scanHuggingFaceTarget(
  targetInput: string,
  requestedType: HuggingFaceSourceType = 'auto',
  hfToken?: string,
): Promise<HuggingFaceScanResult> {
  const parsed = parseHuggingFaceTarget(targetInput, requestedType);
  const candidates: ResolvedHuggingFaceSourceType[] =
    parsed.requestedType === 'auto' ? ['bucket', 'dataset'] : [parsed.requestedType];

  let lastFailure: { status: number; message: string } | null = null;

  for (const sourceType of candidates) {
    const result = await fetchTree(parsed.repoId, sourceType, hfToken);
    if (result.ok) {
      return {
        repoId: parsed.repoId,
        sourceType,
        totalEntries: result.entries.length,
        items: detectDatasetsAndZips(parsed.repoId, result.entries),
      };
    }
    lastFailure = { status: result.status, message: result.message };
    // Only fall back on 404 when auto-detecting
    if (parsed.requestedType !== 'auto' || result.status !== 404) {
      break;
    }
  }

  const status = lastFailure?.status ?? 404;
  if (status === 401 || status === 403) {
    throw new HuggingFaceImportError(
      'Access denied by Hugging Face. Check your Hugging Face Token in Settings.',
      status,
    );
  }
  if (status === 404) {
    throw new HuggingFaceImportError(
      `Could not find "${parsed.repoId}" as a Hugging Face ${parsed.requestedType === 'auto' ? 'bucket or dataset' : parsed.requestedType}. If it is private, verify your Hugging Face Token in Settings.`,
      404,
    );
  }
  throw new HuggingFaceImportError(
    `Failed to scan Hugging Face (${status}): ${lastFailure?.message || 'Unknown error'}`,
    status >= 400 && status < 600 ? status : 502,
  );
}

async function downloadFileToDisk(
  url: string,
  outputPath: string,
  hfToken?: string,
  maxBytes = MAX_FILE_BYTES,
): Promise<number> {
  const headers: Record<string, string> = {};
  if (hfToken && hfToken.trim() !== '') {
    headers.Authorization = `Bearer ${hfToken.trim()}`;
  }
  const response = await fetch(url, { headers, redirect: 'follow' });
  if (!response.ok || !response.body) {
    if (response.status === 401 || response.status === 403) {
      throw new HuggingFaceImportError(
        'Hugging Face rejected the download request. Check your Hugging Face Token in Settings.',
        response.status,
      );
    }
    throw new HuggingFaceImportError(
      `Failed to download file from Hugging Face (${response.status} ${response.statusText})`,
      response.status >= 400 && response.status < 600 ? response.status : 502,
    );
  }

  await fsp.mkdir(path.dirname(outputPath), { recursive: true });
  const nodeStream = Readable.fromWeb(response.body as any);
  let downloadedBytes = 0;
  const sizeLimit = new Transform({
    transform(chunk, _encoding, callback) {
      downloadedBytes += chunk.length;
      if (downloadedBytes > maxBytes) {
        callback(new HuggingFaceImportError('Hugging Face file exceeds the import size limit', 413));
      } else {
        callback(null, chunk);
      }
    },
  });
  await pipeline(nodeStream, sizeLimit, fs.createWriteStream(outputPath, { flags: 'wx' }));
  return downloadedBytes;
}

export async function importHuggingFaceZip(params: {
  repoId: string;
  sourceType: ResolvedHuggingFaceSourceType;
  filePath: string;
  datasetsRoot: string;
  datasetName?: string;
  hfToken?: string;
}) {
  const { repoId, sourceType, filePath, datasetsRoot, hfToken } = params;
  const normalizedFilePath = normalizeHubPath(filePath);
  const baseName = path.posix.basename(normalizedFilePath);
  if (!/\.zip$/i.test(baseName)) {
    throw new HuggingFaceImportError('Selected file is not a .zip archive');
  }

  const datasetName = params.datasetName ? sanitizeDatasetName(params.datasetName) : datasetNameFromZip(baseName);

  const root = path.resolve(datasetsRoot);
  const importsRoot = path.join(root, '.imports');
  await fsp.mkdir(importsRoot, { recursive: true });
  const temporaryZip = path.join(importsRoot, `${randomUUID()}.zip`);

  try {
    const resolveUrl = buildResolveUrl(repoId, sourceType, normalizedFilePath);
    await downloadFileToDisk(resolveUrl, temporaryZip, hfToken);
    return await importDatasetZip(temporaryZip, root, datasetName);
  } catch (error) {
    if (error instanceof DatasetZipImportError || error instanceof HuggingFaceImportError) {
      throw error;
    }
    throw new HuggingFaceImportError(
      error instanceof Error ? error.message : 'Failed to import ZIP from Hugging Face',
      500,
    );
  } finally {
    await fsp.rm(temporaryZip, { force: true }).catch(() => undefined);
  }
}

export async function importHuggingFaceDatasetFolder(params: {
  repoId: string;
  sourceType: ResolvedHuggingFaceSourceType;
  folderPath: string;
  datasetsRoot: string;
  datasetName?: string;
  hfToken?: string;
}) {
  const { repoId, sourceType, folderPath, datasetsRoot, hfToken } = params;
  const normalizedFolder = normalizeHubPath(folderPath, true);
  const fallbackName = normalizedFolder ? path.posix.basename(normalizedFolder) : repoId.split('/')[1] || 'dataset';
  const datasetName = sanitizeDatasetName(params.datasetName || fallbackName);

  const root = path.resolve(datasetsRoot);
  const destination = path.resolve(root, datasetName);
  if (path.dirname(destination) !== root || destination === root) {
    throw new HuggingFaceImportError('Invalid dataset name');
  }

  await fsp.mkdir(root, { recursive: true });
  try {
    await fsp.access(destination);
    throw new HuggingFaceImportError(`A dataset named '${datasetName}' already exists`, 409);
  } catch (error: any) {
    if (error instanceof HuggingFaceImportError) throw error;
    if (error?.code !== 'ENOENT') throw error;
  }

  const tree = await fetchTree(repoId, sourceType, hfToken);
  if (!tree.ok) {
    throw new HuggingFaceImportError(`Failed to list dataset folder (${tree.status}): ${tree.message}`, tree.status);
  }

  const prefix = normalizedFolder ? `${normalizedFolder}/` : '';
  const targetFiles = tree.entries.filter(entry => {
    if (entry.type !== 'file') return false;
    if (prefix && !entry.path.startsWith(prefix)) return false;
    const rel = prefix ? entry.path.slice(prefix.length) : entry.path;
    if (!rel) return false;
    const base = path.posix.basename(rel).toLowerCase();
    if (IGNORED_FILENAMES.has(base)) return false;
    return true;
  });

  if (!targetFiles.length) {
    throw new HuggingFaceImportError('No files found in the selected Hugging Face dataset folder', 404);
  }
  if (targetFiles.length > MAX_IMPORT_FILES) {
    throw new HuggingFaceImportError(
      `Dataset folder contains more than ${MAX_IMPORT_FILES.toLocaleString()} files`,
      413,
    );
  }
  if (targetFiles.some(file => file.size > MAX_FILE_BYTES)) {
    throw new HuggingFaceImportError('Dataset folder contains a file larger than the 100 GB import limit', 413);
  }
  const declaredTotalBytes = targetFiles.reduce((sum, file) => sum + file.size, 0);
  if (declaredTotalBytes > MAX_TOTAL_BYTES) {
    throw new HuggingFaceImportError('Dataset folder exceeds the 500 GB import limit', 413);
  }

  const importsRoot = path.join(root, '.imports');
  const stagePath = path.join(importsRoot, randomUUID());
  await fsp.mkdir(stagePath, { recursive: true });

  let totalBytes = 0;
  try {
    for (const file of targetFiles) {
      const rel = prefix ? file.path.slice(prefix.length) : file.path;
      const segments = rel.split('/').filter(Boolean);
      if (segments.some(seg => seg === '..' || seg === '.')) {
        throw new HuggingFaceImportError(`Unsafe file path in Hugging Face folder: ${rel}`);
      }
      const outputPath = path.resolve(stagePath, ...segments);
      if (outputPath === stagePath || !outputPath.startsWith(stagePath + path.sep)) {
        throw new HuggingFaceImportError(`Unsafe output path: ${rel}`);
      }
      const resolveUrl = buildResolveUrl(repoId, sourceType, file.path);
      const remainingBytes = MAX_TOTAL_BYTES - totalBytes;
      totalBytes += await downloadFileToDisk(resolveUrl, outputPath, hfToken, Math.min(MAX_FILE_BYTES, remainingBytes));
    }

    await refreshDatasetMediaStats(stagePath).catch(error =>
      console.error('Failed to cache imported Hugging Face dataset media count:', error),
    );
    await fsp.rename(stagePath, destination);
  } catch (error) {
    await fsp.rm(stagePath, { recursive: true, force: true }).catch(() => undefined);
    throw error;
  }

  return {
    name: datasetName,
    destination,
    fileCount: targetFiles.length,
    totalUncompressedBytes: totalBytes,
  };
}
