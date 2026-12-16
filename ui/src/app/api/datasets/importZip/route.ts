import fsp from 'fs/promises';
import path from 'path';
import { randomUUID } from 'crypto';
import { NextRequest, NextResponse } from 'next/server';
import { getDatasetsRoot } from '@/server/settings';
import { DatasetZipImportError, datasetNameFromZip, importDatasetZip } from '@/server/datasetZipImport';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
export const maxDuration = 900;

const MAX_UPLOAD_BYTES = 100 * 1024 ** 3;
const MAX_CHUNK_BYTES = 16 * 1024 ** 2;
const STALE_UPLOAD_MS = 7 * 24 * 60 * 60 * 1000;
const STALE_IMPORT_MS = 30 * 60 * 1000;
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

type ImportResult = Awaited<ReturnType<typeof importDatasetZip>>;
type UploadStatus = 'uploading' | 'importing' | 'complete' | 'failed';
type UploadMetadata = {
  version: 1;
  uploadId: string;
  fileName: string;
  datasetName: string;
  size: number;
  uploadedBytes: number;
  lastModified: number;
  status: UploadStatus;
  updatedAt: string;
  result?: ImportResult;
  error?: string;
};

const uploadLocks = new Map<string, Promise<unknown>>();

function errorResponse(message: string, status = 400, extra: Record<string, unknown> = {}) {
  return NextResponse.json({ error: message, ...extra }, { status });
}

function isUploadId(value: string | null): value is string {
  return !!value && UUID_RE.test(value);
}

function parsePositiveSize(value: unknown): number | null {
  const size = Number(value);
  return Number.isSafeInteger(size) && size > 0 && size <= MAX_UPLOAD_BYTES ? size : null;
}

async function getRoots() {
  const datasetsRoot = path.resolve(await getDatasetsRoot());
  const importsRoot = path.join(datasetsRoot, '.imports');
  await fsp.mkdir(importsRoot, { recursive: true });
  return { datasetsRoot, importsRoot };
}

function metadataPath(importsRoot: string, uploadId: string) {
  return path.join(importsRoot, `${uploadId}.json`);
}

function partPath(importsRoot: string, uploadId: string) {
  return path.join(importsRoot, `${uploadId}.part`);
}

async function readMetadata(importsRoot: string, uploadId: string): Promise<UploadMetadata | null> {
  try {
    const parsed = JSON.parse(await fsp.readFile(metadataPath(importsRoot, uploadId), 'utf8')) as UploadMetadata;
    if (parsed.version !== 1 || parsed.uploadId !== uploadId || !parsePositiveSize(parsed.size)) return null;
    return parsed;
  } catch {
    return null;
  }
}

async function writeMetadata(importsRoot: string, metadata: UploadMetadata) {
  metadata.updatedAt = new Date().toISOString();
  const destination = metadataPath(importsRoot, metadata.uploadId);
  const temporary = `${destination}.${randomUUID()}.tmp`;
  await fsp.writeFile(temporary, JSON.stringify(metadata));
  try {
    try {
      await fsp.rename(temporary, destination);
    } catch (error: any) {
      if (error?.code !== 'EEXIST' && error?.code !== 'EPERM') throw error;
      await fsp.rm(destination, { force: true });
      await fsp.rename(temporary, destination);
    }
  } finally {
    await fsp.rm(temporary, { force: true }).catch(() => undefined);
  }
}

async function removeUpload(importsRoot: string, uploadId: string) {
  await Promise.all([
    fsp.rm(metadataPath(importsRoot, uploadId), { force: true }),
    fsp.rm(partPath(importsRoot, uploadId), { force: true }),
  ]);
}

async function removeStaleUploads(importsRoot: string) {
  const entries = await fsp.readdir(importsRoot, { withFileTypes: true }).catch(() => []);
  const now = Date.now();
  await Promise.all(
    entries.map(async entry => {
      if (!entry.isFile() || !/^[0-9a-f-]+\.(?:json|part)$/i.test(entry.name)) return;
      const itemPath = path.join(importsRoot, entry.name);
      const stats = await fsp.stat(itemPath).catch(() => null);
      if (stats && now - stats.mtimeMs > STALE_UPLOAD_MS) await fsp.rm(itemPath, { force: true });
    }),
  );
}

async function withUploadLock<T>(uploadId: string, operation: () => Promise<T>): Promise<T> {
  const previous = uploadLocks.get(uploadId) ?? Promise.resolve();
  const current = previous.catch(() => undefined).then(operation);
  uploadLocks.set(uploadId, current);
  try {
    return await current;
  } finally {
    if (uploadLocks.get(uploadId) === current) uploadLocks.delete(uploadId);
  }
}

function publicStatus(metadata: UploadMetadata) {
  return {
    uploadId: metadata.uploadId,
    fileName: metadata.fileName,
    datasetName: metadata.datasetName,
    size: metadata.size,
    uploadedBytes: metadata.uploadedBytes,
    status: metadata.status,
    result: metadata.result,
    error: metadata.error,
  };
}

export async function GET(request: NextRequest) {
  const uploadId = request.nextUrl.searchParams.get('uploadId');
  if (!isUploadId(uploadId)) return errorResponse('Invalid uploadId');
  const { importsRoot } = await getRoots();
  const metadata = await readMetadata(importsRoot, uploadId);
  if (!metadata) return errorResponse('Upload not found or expired', 404);
  return NextResponse.json(publicStatus(metadata));
}

export async function POST(request: NextRequest) {
  const action = request.nextUrl.searchParams.get('action');

  try {
    const { datasetsRoot, importsRoot } = await getRoots();

    if (action === 'start') {
      const body = (await request.json()) as {
        fileName?: unknown;
        size?: unknown;
        lastModified?: unknown;
        resumeUploadId?: unknown;
      };
      const fileName = typeof body.fileName === 'string' ? path.basename(body.fileName.trim()) : '';
      const size = parsePositiveSize(body.size);
      const lastModified = Number(body.lastModified) || 0;
      if (!fileName || !/\.zip$/i.test(fileName)) return errorResponse('Dataset imports must be .zip files');
      if (!size) return errorResponse('The ZIP must be between 1 byte and 100 GB');
      const datasetName = datasetNameFromZip(fileName);

      const resumeUploadId = typeof body.resumeUploadId === 'string' ? body.resumeUploadId : null;
      if (isUploadId(resumeUploadId)) {
        const existing = await readMetadata(importsRoot, resumeUploadId);
        if (
          existing &&
          existing.fileName === fileName &&
          existing.size === size &&
          existing.lastModified === lastModified
        ) {
          return NextResponse.json(publicStatus(existing));
        }
      }

      const destination = path.join(datasetsRoot, datasetName);
      if (await fsp.stat(destination).then(() => true).catch(() => false)) {
        return errorResponse(`A dataset named '${datasetName}' already exists`, 409);
      }

      await removeStaleUploads(importsRoot);
      const uploadId = randomUUID();
      const metadata: UploadMetadata = {
        version: 1,
        uploadId,
        fileName,
        datasetName,
        size,
        uploadedBytes: 0,
        lastModified,
        status: 'uploading',
        updatedAt: new Date().toISOString(),
      };
      await fsp.writeFile(partPath(importsRoot, uploadId), Buffer.alloc(0), { flag: 'wx' });
      await writeMetadata(importsRoot, metadata);
      return NextResponse.json(publicStatus(metadata));
    }

    const uploadId = request.nextUrl.searchParams.get('uploadId');
    if (!isUploadId(uploadId)) return errorResponse('Invalid uploadId');

    if (action === 'chunk') {
      const offset = Number(request.nextUrl.searchParams.get('offset'));
      if (!Number.isSafeInteger(offset) || offset < 0) return errorResponse('Invalid upload offset');
      const contentLength = Number(request.headers.get('content-length'));
      if (!Number.isSafeInteger(contentLength) || contentLength < 1 || contentLength > MAX_CHUNK_BYTES) {
        return errorResponse(`Each upload chunk must be between 1 byte and ${MAX_CHUNK_BYTES / 1024 ** 2} MB`);
      }
      const buffer = Buffer.from(await request.arrayBuffer());
      if (buffer.length !== contentLength) return errorResponse('Upload chunk ended before all bytes arrived');

      return await withUploadLock(uploadId, async () => {
        const metadata = await readMetadata(importsRoot, uploadId);
        if (!metadata) return errorResponse('Upload not found or expired', 404);
        if (metadata.status !== 'uploading') return NextResponse.json(publicStatus(metadata));
        if (offset < metadata.uploadedBytes && offset + buffer.length <= metadata.uploadedBytes) {
          return NextResponse.json(publicStatus(metadata));
        }
        if (offset !== metadata.uploadedBytes) {
          return errorResponse('Upload offset is out of date', 409, { uploadedBytes: metadata.uploadedBytes });
        }
        if (offset + buffer.length > metadata.size) return errorResponse('Upload exceeds the declared ZIP size');

        const handle = await fsp.open(partPath(importsRoot, uploadId), 'r+');
        try {
          let written = 0;
          while (written < buffer.length) {
            const result = await handle.write(buffer, written, buffer.length - written, offset + written);
            if (result.bytesWritten < 1) throw new Error('Upload stopped while writing a ZIP chunk');
            written += result.bytesWritten;
          }
          await handle.sync();
        } finally {
          await handle.close();
        }
        metadata.uploadedBytes += buffer.length;
        await writeMetadata(importsRoot, metadata);
        return NextResponse.json(publicStatus(metadata));
      });
    }

    if (action === 'finish') {
      return await withUploadLock(uploadId, async () => {
        const metadata = await readMetadata(importsRoot, uploadId);
        if (!metadata) return errorResponse('Upload not found or expired', 404);
        if (metadata.status === 'complete') return NextResponse.json(publicStatus(metadata));
        if (metadata.uploadedBytes !== metadata.size) {
          return errorResponse('Upload is incomplete', 409, { uploadedBytes: metadata.uploadedBytes });
        }
        if (metadata.status === 'importing') {
          const age = Date.now() - Date.parse(metadata.updatedAt);
          if (Number.isFinite(age) && age < STALE_IMPORT_MS) {
            return NextResponse.json(publicStatus(metadata), { status: 202 });
          }
        }

        const destination = path.join(datasetsRoot, metadata.datasetName);
        if (await fsp.stat(destination).then(stats => stats.isDirectory()).catch(() => false)) {
          metadata.status = 'complete';
          metadata.result ??= {
            name: metadata.datasetName,
            destination,
            fileCount: 0,
            totalUncompressedBytes: 0,
            unwrappedDirectory: null,
          };
          delete metadata.error;
          await writeMetadata(importsRoot, metadata);
          await fsp.rm(partPath(importsRoot, uploadId), { force: true });
          return NextResponse.json(publicStatus(metadata));
        }

        metadata.status = 'importing';
        delete metadata.error;
        await writeMetadata(importsRoot, metadata);
        try {
          metadata.result = await importDatasetZip(
            partPath(importsRoot, uploadId),
            datasetsRoot,
            metadata.datasetName,
          );
          metadata.status = 'complete';
          await writeMetadata(importsRoot, metadata);
          await fsp.rm(partPath(importsRoot, uploadId), { force: true });
          return NextResponse.json(publicStatus(metadata));
        } catch (error) {
          metadata.status = 'failed';
          metadata.error = error instanceof Error ? error.message : 'Failed to import dataset ZIP';
          await writeMetadata(importsRoot, metadata);
          throw error;
        }
      });
    }

    if (action === 'cancel') {
      await withUploadLock(uploadId, () => removeUpload(importsRoot, uploadId));
      return NextResponse.json({ ok: true });
    }

    return errorResponse('Unknown upload action');
  } catch (error) {
    console.error('Dataset ZIP import failed:', error);
    if (error instanceof DatasetZipImportError) {
      return errorResponse(error.message, error.status);
    }
    return errorResponse(error instanceof Error ? error.message : 'Failed to import dataset ZIP', 500);
  }
}
