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

async function saveUpload(file: File, outputPath: string) {
  const handle = await fsp.open(outputPath, 'wx');
  const reader = file.stream().getReader();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      let offset = 0;
      while (offset < value.byteLength) {
        const { bytesWritten } = await handle.write(value, offset, value.byteLength - offset, null);
        if (bytesWritten < 1) throw new Error('Upload stopped before the ZIP was fully written');
        offset += bytesWritten;
      }
    }
  } finally {
    reader.releaseLock();
    await handle.close();
  }
}

export async function POST(request: NextRequest) {
  let temporaryZip: string | null = null;
  try {
    const formData = await request.formData();
    const upload = formData.get('file');
    if (!(upload instanceof File)) {
      return NextResponse.json({ error: 'Choose a ZIP file to import' }, { status: 400 });
    }
    if (!/\.zip$/i.test(upload.name)) {
      return NextResponse.json({ error: 'Dataset imports must be .zip files' }, { status: 400 });
    }
    if (upload.size < 1 || upload.size > MAX_UPLOAD_BYTES) {
      return NextResponse.json({ error: 'The ZIP must be between 1 byte and 100 GB' }, { status: 400 });
    }

    const datasetName = datasetNameFromZip(upload.name);
    const datasetsRoot = path.resolve(await getDatasetsRoot());
    const importsRoot = path.join(datasetsRoot, '.imports');
    await fsp.mkdir(importsRoot, { recursive: true });
    temporaryZip = path.join(importsRoot, `${randomUUID()}.zip`);
    await saveUpload(upload, temporaryZip);

    const result = await importDatasetZip(temporaryZip, datasetsRoot, datasetName);
    return NextResponse.json({ success: true, ...result });
  } catch (error) {
    console.error('Dataset ZIP import failed:', error);
    if (error instanceof DatasetZipImportError) {
      return NextResponse.json({ error: error.message }, { status: error.status });
    }
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Failed to import dataset ZIP' },
      { status: 500 },
    );
  } finally {
    if (temporaryZip) await fsp.rm(temporaryZip, { force: true }).catch(() => undefined);
  }
}
