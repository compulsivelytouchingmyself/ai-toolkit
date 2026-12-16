import { NextRequest, NextResponse } from 'next/server';
import { getHFToken } from '@/server/settings';
import { HuggingFaceImportError, HuggingFaceSourceType, scanHuggingFaceTarget } from '@/server/huggingfaceDatasets';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

export async function POST(request: NextRequest) {
  try {
    const body = (await request.json().catch(() => ({}))) as {
      target?: string;
      sourceType?: HuggingFaceSourceType;
    };

    const target = typeof body.target === 'string' ? body.target : '';
    const sourceType: HuggingFaceSourceType =
      body.sourceType === 'bucket' || body.sourceType === 'dataset' ? body.sourceType : 'auto';

    const hfToken = await getHFToken();
    const result = await scanHuggingFaceTarget(target, sourceType, hfToken);
    return NextResponse.json({
      ...result,
      hasToken: Boolean(hfToken && hfToken.trim() !== ''),
    });
  } catch (error) {
    console.error('Hugging Face dataset scan failed:', error);
    if (error instanceof HuggingFaceImportError) {
      return NextResponse.json({ error: error.message }, { status: error.status });
    }
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Failed to scan Hugging Face location' },
      { status: 500 },
    );
  }
}
