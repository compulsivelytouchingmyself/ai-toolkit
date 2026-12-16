import { NextResponse } from 'next/server';
import fsp from 'fs/promises';
import path from 'path';
import { DatasetMediaStats, readDatasetMediaStats, refreshDatasetMediaStats } from '@/server/datasetMediaStats';
import { getDatasetsRoot } from '@/server/settings';

export async function GET() {
  try {
    const datasetsPath = await getDatasetsRoot();
    await fsp.mkdir(datasetsPath, { recursive: true });

    const entries = (await fsp.readdir(datasetsPath, { withFileTypes: true })).filter(
      entry => !entry.name.startsWith('.'),
    );
    const result: Record<string, DatasetMediaStats | null> = {};

    await Promise.all(
      entries.map(async entry => {
        const datasetPath = path.join(datasetsPath, entry.name);
        let isDirectory = entry.isDirectory();
        if (entry.isSymbolicLink()) {
          const target = await fsp.stat(datasetPath).catch(() => null);
          isDirectory = !!target?.isDirectory();
        }
        if (!isDirectory) return;
        result[entry.name] = await readDatasetMediaStats(datasetPath);
      }),
    );

    return NextResponse.json(result);
  } catch (error) {
    console.error('Failed to count dataset media:', error);
    return NextResponse.json({ error: 'Failed to count dataset media' }, { status: 500 });
  }
}

export async function POST(request: Request) {
  try {
    const body = await request.json();
    const datasetName = body?.datasetName;
    if (typeof datasetName !== 'string' || datasetName.trim() === '') {
      return NextResponse.json({ error: 'Invalid dataset name' }, { status: 400 });
    }

    const datasetsPath = path.resolve(await getDatasetsRoot());
    const datasetPath = path.resolve(datasetsPath, datasetName);
    if (path.dirname(datasetPath) !== datasetsPath || datasetPath === datasetsPath) {
      return NextResponse.json({ error: 'Invalid dataset name' }, { status: 400 });
    }
    const datasetStat = await fsp.stat(datasetPath).catch(() => null);
    if (!datasetStat?.isDirectory()) {
      return NextResponse.json({ error: `Dataset '${datasetName}' was not found` }, { status: 404 });
    }

    return NextResponse.json(await refreshDatasetMediaStats(datasetPath));
  } catch (error) {
    console.error('Failed to refresh dataset media count:', error);
    return NextResponse.json({ error: 'Failed to refresh dataset media count' }, { status: 500 });
  }
}
