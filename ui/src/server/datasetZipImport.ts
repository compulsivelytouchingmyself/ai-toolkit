import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import { pipeline } from 'stream/promises';
import { randomUUID } from 'crypto';
import yauzl, { Entry, ZipFile } from 'yauzl';
import { refreshDatasetMediaStats } from '@/server/datasetMediaStats';

const MAX_ENTRIES = 100_000;
const MAX_FILE_BYTES = 100 * 1024 ** 3;
const MAX_TOTAL_BYTES = 500 * 1024 ** 3;
const MAX_COMPRESSION_RATIO = 10_000;

type ScannedFile = {
  entryName: string;
  relativePath: string;
  compressedSize: number;
  uncompressedSize: number;
};

export type DatasetZipInspection = {
  files: ScannedFile[];
  wrapperDirectory: string | null;
  totalUncompressedBytes: number;
};

export class DatasetZipImportError extends Error {
  status: number;

  constructor(message: string, status = 400) {
    super(message);
    this.name = 'DatasetZipImportError';
    this.status = status;
  }
}

export function datasetNameFromZip(fileName: string): string {
  const archiveName = path.basename(fileName.trim());
  const stem = archiveName.replace(/\.zip$/i, '').replace(/_dataset$/i, '');
  const name = stem
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  if (!name) throw new DatasetZipImportError('The ZIP filename does not contain a usable dataset name');
  return name;
}

function openZip(zipPath: string): Promise<ZipFile> {
  return new Promise((resolve, reject) => {
    yauzl.open(zipPath, { lazyEntries: true, validateEntrySizes: true }, (error, zipFile) => {
      if (error || !zipFile) reject(error || new Error('Unable to open ZIP archive'));
      else resolve(zipFile);
    });
  });
}

function normalizedEntryName(entryName: string): string {
  if (entryName.includes('\0')) throw new DatasetZipImportError('The ZIP contains an invalid filename');
  const slashName = entryName.replace(/\\/g, '/');
  if (/^[a-zA-Z]:/.test(slashName) || slashName.startsWith('/')) {
    throw new DatasetZipImportError(`Unsafe absolute path in ZIP: ${entryName}`);
  }
  const parts = slashName.split('/').filter(Boolean);
  if (parts.some(part => part === '..')) {
    throw new DatasetZipImportError(`Unsafe parent path in ZIP: ${entryName}`);
  }
  return parts.join('/');
}

function isJunkEntry(normalizedName: string): boolean {
  const parts = normalizedName.split('/');
  const baseName = parts.at(-1)?.toLowerCase();
  return parts[0] === '__MACOSX' || baseName === '.ds_store' || baseName === 'thumbs.db';
}

function isDirectory(entry: Entry): boolean {
  return /\/$/.test(entry.fileName);
}

function isSymlink(entry: Entry): boolean {
  const unixMode = (entry.externalFileAttributes >>> 16) & 0xffff;
  return (unixMode & 0o170000) === 0o120000;
}

async function readEntries(zipPath: string): Promise<Entry[]> {
  const zipFile = await openZip(zipPath);
  return await new Promise<Entry[]>((resolve, reject) => {
    const entries: Entry[] = [];
    let settled = false;
    const fail = (error: unknown) => {
      if (settled) return;
      settled = true;
      zipFile.close();
      reject(error);
    };
    zipFile.on('error', fail);
    zipFile.on('entry', entry => {
      entries.push(entry);
      if (entries.length > MAX_ENTRIES) {
        fail(new DatasetZipImportError(`ZIP contains more than ${MAX_ENTRIES.toLocaleString()} entries`));
        return;
      }
      zipFile.readEntry();
    });
    zipFile.on('end', () => {
      if (settled) return;
      settled = true;
      resolve(entries);
    });
    zipFile.readEntry();
  });
}

export async function inspectDatasetZip(zipPath: string): Promise<DatasetZipInspection> {
  let entries: Entry[];
  try {
    entries = await readEntries(zipPath);
  } catch (error) {
    if (error instanceof DatasetZipImportError) throw error;
    throw new DatasetZipImportError(`Invalid ZIP archive: ${error instanceof Error ? error.message : String(error)}`);
  }
  const candidates: Omit<ScannedFile, 'relativePath'>[] = [];
  let totalUncompressedBytes = 0;

  for (const entry of entries) {
    const normalizedName = normalizedEntryName(entry.fileName);
    if (!normalizedName || isDirectory(entry) || isJunkEntry(normalizedName)) continue;
    if (entry.isEncrypted()) throw new DatasetZipImportError('Encrypted ZIP files are not supported');
    if (isSymlink(entry))
      throw new DatasetZipImportError(`Symbolic links are not allowed in dataset ZIPs: ${entry.fileName}`);
    if (entry.uncompressedSize > MAX_FILE_BYTES) {
      throw new DatasetZipImportError(`A ZIP entry exceeds the ${MAX_FILE_BYTES / 1024 ** 3} GB per-file limit`);
    }
    const ratio = entry.uncompressedSize / Math.max(1, entry.compressedSize);
    if (ratio > MAX_COMPRESSION_RATIO) {
      throw new DatasetZipImportError(`Suspicious compression ratio in ZIP entry: ${entry.fileName}`);
    }
    totalUncompressedBytes += entry.uncompressedSize;
    if (totalUncompressedBytes > MAX_TOTAL_BYTES) {
      throw new DatasetZipImportError(`ZIP expands beyond the ${MAX_TOTAL_BYTES / 1024 ** 3} GB import limit`);
    }
    candidates.push({
      entryName: normalizedName,
      compressedSize: entry.compressedSize,
      uncompressedSize: entry.uncompressedSize,
    });
  }

  if (!candidates.length) throw new DatasetZipImportError('The ZIP does not contain any dataset files');

  const firstParts = candidates[0].entryName.split('/');
  const wrapperDirectory =
    firstParts.length > 1 &&
    candidates.every(candidate => {
      const parts = candidate.entryName.split('/');
      return parts.length > 1 && parts[0] === firstParts[0];
    })
      ? firstParts[0]
      : null;

  const seen = new Set<string>();
  const files = candidates.map(candidate => {
    const relativePath = wrapperDirectory
      ? candidate.entryName.slice(wrapperDirectory.length + 1)
      : candidate.entryName;
    if (!relativePath) throw new DatasetZipImportError('The ZIP contains an empty file path');
    const collisionKey = relativePath.toLowerCase();
    if (seen.has(collisionKey)) throw new DatasetZipImportError(`Duplicate file path in ZIP: ${relativePath}`);
    seen.add(collisionKey);
    return { ...candidate, relativePath };
  });

  return { files, wrapperDirectory, totalUncompressedBytes };
}

function openReadStream(zipFile: ZipFile, entry: Entry): Promise<NodeJS.ReadableStream> {
  return new Promise((resolve, reject) => {
    zipFile.openReadStream(entry, (error, stream) => {
      if (error || !stream) reject(error || new Error(`Unable to read ${entry.fileName}`));
      else resolve(stream);
    });
  });
}

async function extractInspectedZip(zipPath: string, stagePath: string, inspection: DatasetZipInspection) {
  const expected = new Map(inspection.files.map(file => [file.entryName, file]));
  const zipFile = await openZip(zipPath);

  await new Promise<void>((resolve, reject) => {
    let settled = false;
    let extractedFiles = 0;
    const fail = (error: unknown) => {
      if (settled) return;
      settled = true;
      zipFile.close();
      reject(error);
    };
    zipFile.on('error', fail);
    zipFile.on('entry', entry => {
      void (async () => {
        const normalizedName = normalizedEntryName(entry.fileName);
        const file = expected.get(normalizedName);
        if (!file) {
          zipFile.readEntry();
          return;
        }
        const outputPath = path.resolve(stagePath, ...file.relativePath.split('/'));
        if (outputPath === stagePath || !outputPath.startsWith(stagePath + path.sep)) {
          throw new DatasetZipImportError(`Unsafe output path in ZIP: ${entry.fileName}`);
        }
        await fsp.mkdir(path.dirname(outputPath), { recursive: true });
        const input = await openReadStream(zipFile, entry);
        await pipeline(input, fs.createWriteStream(outputPath, { flags: 'wx' }));
        extractedFiles += 1;
        zipFile.readEntry();
      })().catch(fail);
    });
    zipFile.on('end', () => {
      if (settled) return;
      if (extractedFiles !== inspection.files.length) {
        fail(new DatasetZipImportError('ZIP contents changed while the dataset was being imported'));
        return;
      }
      settled = true;
      resolve();
    });
    zipFile.readEntry();
  });
}

export async function importDatasetZip(zipPath: string, datasetsRoot: string, datasetName: string) {
  const root = path.resolve(datasetsRoot);
  const destination = path.resolve(root, datasetName);
  if (path.dirname(destination) !== root || destination === root) {
    throw new DatasetZipImportError('Invalid dataset name');
  }
  await fsp.mkdir(root, { recursive: true });
  try {
    await fsp.access(destination);
    throw new DatasetZipImportError(`A dataset named '${datasetName}' already exists`, 409);
  } catch (error: any) {
    if (error instanceof DatasetZipImportError) throw error;
    if (error?.code !== 'ENOENT') throw error;
  }

  const inspection = await inspectDatasetZip(zipPath);
  const importsRoot = path.join(root, '.imports');
  const stagePath = path.join(importsRoot, randomUUID());
  await fsp.mkdir(stagePath, { recursive: true });
  try {
    await extractInspectedZip(zipPath, stagePath, inspection);
    await refreshDatasetMediaStats(stagePath).catch(error =>
      console.error('Failed to cache imported dataset media count:', error),
    );
    await fsp.rename(stagePath, destination);
  } catch (error) {
    await fsp.rm(stagePath, { recursive: true, force: true });
    throw error;
  }

  return {
    name: datasetName,
    destination,
    fileCount: inspection.files.length,
    totalUncompressedBytes: inspection.totalUncompressedBytes,
    unwrappedDirectory: inspection.wrapperDirectory,
  };
}
