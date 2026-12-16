import { NextRequest, NextResponse } from 'next/server';
import { getDatasetsRoot, getHFToken } from '@/server/settings';
import { DatasetZipImportError } from '@/server/datasetZipImport';
import {
  HuggingFaceImportError,
  ResolvedHuggingFaceSourceType,
  importHuggingFaceDatasetFolder,
  importHuggingFaceZip,
  parseHuggingFaceTarget,
} from '@/server/huggingfaceDatasets';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
export const maxDuration = 900;

export async function POST(request: NextRequest) {
  try {
    const body = (await request.json().catch(() => ({}))) as {
      repoId?: string;
      sourceType?: ResolvedHuggingFaceSourceType;
      kind?: 'zip' | 'dataset';
      path?: string;
      datasetName?: string;
    };

    const repoIdInput = typeof body.repoId === 'string' ? body.repoId.trim() : '';
    const sourceType = body.sourceType;
    const kind = body.kind;
    const itemPath = typeof body.path === 'string' ? body.path : '';
    const datasetName = typeof body.datasetName === 'string' ? body.datasetName.trim() : undefined;

    if (!repoIdInput || (sourceType !== 'bucket' && sourceType !== 'dataset')) {
      return NextResponse.json({ error: 'Invalid Hugging Face source' }, { status: 400 });
    }
    if (kind !== 'zip' && kind !== 'dataset') {
      return NextResponse.json({ error: 'Invalid import item type' }, { status: 400 });
    }
    if (kind === 'zip' && !itemPath) {
      return NextResponse.json({ error: 'Missing ZIP file path' }, { status: 400 });
    }

    const { repoId } = parseHuggingFaceTarget(repoIdInput, sourceType);

    const [datasetsRoot, hfToken] = await Promise.all([getDatasetsRoot(), getHFToken()]);

    const result =
      kind === 'zip'
        ? await importHuggingFaceZip({
            repoId,
            sourceType,
            filePath: itemPath,
            datasetsRoot,
            datasetName,
            hfToken,
          })
        : await importHuggingFaceDatasetFolder({
            repoId,
            sourceType,
            folderPath: itemPath,
            datasetsRoot,
            datasetName,
            hfToken,
          });

    return NextResponse.json({ success: true, ...result });
  } catch (error) {
    console.error('Hugging Face dataset import failed:', error);
    if (error instanceof DatasetZipImportError || error instanceof HuggingFaceImportError) {
      return NextResponse.json({ error: error.message }, { status: error.status });
    }
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Failed to import from Hugging Face' },
      { status: 500 },
    );
  }
}
