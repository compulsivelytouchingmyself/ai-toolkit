import { NextResponse } from 'next/server';
import fsp from 'fs/promises';
import path from 'path';
import { countRootDatasetMedia, DatasetMediaStats } from '@/server/datasetMediaStats';
import { getDatasetsRoot } from '@/server/settings';

export async function GET() {
  try {
    const datasetsPath = await getDatasetsRoot();
    await fsp.mkdir(datasetsPath, { recursive: true });

    const entries = (await fsp.readdir(datasetsPath, { withFileTypes: true })).filter(
      entry => !entry.name.startsWith('.'),
    );
    const result: Record<string, DatasetMediaStats> = {};

    await Promise.all(
      entries.map(async entry => {
        const datasetPath = path.join(datasetsPath, entry.name);
        let isDirectory = entry.isDirectory();
        if (entry.isSymbolicLink()) {
          const target = await fsp.stat(datasetPath).catch(() => null);
          isDirectory = !!target?.isDirectory();
        }
        if (!isDirectory) return;
        result[entry.name] = await countRootDatasetMedia(datasetPath);
      }),
    );

    return NextResponse.json(result);
  } catch (error) {
    console.error('Failed to count dataset media:', error);
    return NextResponse.json({ error: 'Failed to count dataset media' }, { status: 500 });
  }
}
