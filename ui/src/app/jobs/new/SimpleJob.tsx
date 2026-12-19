'use client';
import { useMemo, useState, useEffect } from 'react';
import {
  ModelArch,
  quantizationOptions,
  defaultQtype,
  jobTypeOptions,
  SampleTags,
  getPromptBoxFormat,
} from './options';
import { useModelArchs } from '@/extensions/modelArchs';
import {
  defaultCompileOptions,
  defaultDatasetConfig,
  defaultDatasetRotationConfig,
  defaultInverseDOPFields,
} from './jobConfig';
import { GroupedSelectOption, JobConfig, SelectOption } from '@/types';
import { objectCopy, tagsToObj, objToTags } from '@/utils/basic';
import {
  TextInput,
  TextAreaInput,
  SelectInput,
  Checkbox,
  FormGroup,
  NumberInput,
  SliderInput,
  CreatableSelectInput,
} from '@/components/formInputs';
import Card from '@/components/Card';
import { X, Copy, Wand2, SquareDashed, Info, AlertTriangle } from 'lucide-react';
import { openDoc } from '@/components/DocModal';
import { getDoc } from '@/docs';
import { openUpsamplePromptsModal, toAspectRatio } from '@/components/UpsamplePromptsModal';
import { openPromptBoxEditor } from '@/components/PromptBoxEditorModal';
import AddSingleImageModal, { openAddImageModal } from '@/components/AddSingleImageModal';
import SampleControlImage from '@/components/SampleControlImage';
import { FlipHorizontal2, FlipVertical2 } from 'lucide-react';
import { handleModelArchChange } from './utils';
import { IoFlaskSharp } from 'react-icons/io5';
import { isMac } from '@/helpers/basic';

type TokenListInputProps = {
  label?: string;
  value?: string[] | null;
  onChange: (tokens: string[] | undefined) => void;
  placeholder?: string;
  docKey?: string | null;
  className?: string;
  disabled?: boolean;
};

const parseTokenList = (raw: string): string[] =>
  raw
    .split(',')
    .map(t => t.trim())
    .filter(Boolean);

function TokenListInput({
  label,
  value,
  onChange,
  placeholder,
  docKey = null,
  className,
  disabled,
}: TokenListInputProps) {
  const [draft, setDraft] = useState<string>((value || []).join(', '));

  useEffect(() => {
    const incoming = (value || []).map(v => v.trim()).filter(Boolean);
    const current = parseTokenList(draft);
    if (incoming.join('|') !== current.join('|')) {
      setDraft(incoming.join(', '));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);

  return (
    <TextInput
      label={label}
      docKey={docKey}
      className={className}
      value={draft}
      disabled={disabled}
      placeholder={placeholder}
      onChange={raw => {
        setDraft(raw);
        const parsed = parseTokenList(raw);
        onChange(parsed.length > 0 ? parsed : undefined);
      }}
    />
  );
}

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
  status: 'idle' | 'saving' | 'success' | 'error';
  handleSubmit: (event: React.FormEvent<HTMLFormElement>) => void;
  runId: string | null;
  gpuIDs: string | null;
  setGpuIDs: (value: string | null) => void;
  gpuList: any;
  datasetOptions: any;
  isLoading?: boolean;
};

const isDev = process.env.NODE_ENV === 'development';

export default function SimpleJob({
  jobConfig,
  setJobConfig,
  handleSubmit,
  status,
  runId,
  gpuIDs,
  setGpuIDs,
  gpuList,
  datasetOptions,
  isLoading,
}: Props) {
  const { archs: modelArchs, groupedModelOptions } = useModelArchs();
  const modelArch = useMemo(() => {
    return modelArchs.find(a => a.name === jobConfig.config.process[0].model.arch) as ModelArch;
  }, [modelArchs, jobConfig.config.process[0].model.arch]);
  // archs whose prompts carry boxes get the prompt box editor
  const promptBoxFormat = getPromptBoxFormat(modelArch);

  const jobType = useMemo(() => {
    return jobTypeOptions.find(j => j.value === jobConfig.config.process[0].type);
  }, [jobConfig.config.process[0].type]);

  const disableSections = useMemo(() => {
    let sections: string[] = [];
    if (modelArch?.disableSections) {
      sections = sections.concat(modelArch.disableSections);
    }
    if (jobType?.disableSections) {
      sections = sections.concat(jobType.disableSections);
    }
    return sections;
  }, [modelArch, jobType]);

  const isVideoModel = !!(modelArch?.group === 'video');
  const isAudioModel = !!(modelArch?.group === 'audio');
  // text-generating models: samples are media in, text out (no size)
  const isLlmModel = !!(modelArch?.group === 'llm');

  const hasRotationEnabled = useMemo(() => {
    const rotTrain = jobConfig.config.process[0].train.dataset_rotation;
    if (rotTrain?.enabled) return true;
    return jobConfig.config.process[0].datasets.some(d => !d.is_reg && d.rotation?.enabled);
  }, [jobConfig.config.process]);

  const resolvedConceptPeers = useMemo(() => {
    const processCfg = jobConfig.config.process[0];
    const datasets = processCfg.datasets || [];
    const trainCfg = processCfg.train;
    const globalTrigger = processCfg.trigger_word?.trim() || '';
    const globalClass = trainCfg.diff_output_preservation_class?.trim() || '';
    const globalPeers = (trainCfg.inverse_dop_tokens || []).map(t => String(t).trim()).filter(Boolean);
    const autoPeers = trainCfg.inverse_dop_auto_peers !== false;

    const perDs = datasets.map((ds, idx) => {
      const dsTrigger = ds.trigger_word?.trim() || '';
      const dsCaption = ds.default_caption?.trim() || '';
      const conceptToken = dsTrigger || dsCaption || globalTrigger || '';
      const dopClass = ds.diff_output_preservation_class?.trim() || globalClass || '';
      const rawGroup = ds.rotation_dataset_id || ds.rotation_group || ds.name || '';
      const groupId = rawGroup.trim() !== '' ? rawGroup.trim() : null;
      let label = (ds.rotation_label || ds.name || '').trim();
      if (!label && ds.folder_path && ds.folder_path.trim() !== '') {
        const parts = ds.folder_path.replace(/[\\/]+$/, '').split(/[\\/]/);
        label = parts[parts.length - 1] || '';
      }
      if (!label) label = `Dataset ${idx + 1}`;
      return { idx, ds, isReg: Boolean(ds.is_reg), conceptToken, dopClass, groupId, label };
    });

    return perDs
      .filter(item => !item.isReg)
      .map(item => {
        const candidates: string[] = [];
        if (Array.isArray(item.ds.inverse_dop_tokens)) {
          candidates.push(...item.ds.inverse_dop_tokens);
        } else {
          if (autoPeers) {
            for (const other of perDs) {
              if (other.idx === item.idx || other.isReg) continue;
              if (item.groupId !== null && other.groupId !== null && item.groupId === other.groupId) continue;
              if (other.conceptToken) candidates.push(other.conceptToken);
            }
          }
          candidates.push(...globalPeers);
        }
        const seen = new Set<string>();
        const peers: string[] = [];
        for (const cand of candidates) {
          const s = String(cand).trim();
          if (!s || s === item.conceptToken || seen.has(s)) continue;
          seen.add(s);
          peers.push(s);
        }
        return {
          idx: item.idx,
          label: item.label,
          conceptToken: item.conceptToken,
          dopClass: item.dopClass,
          peers,
        };
      });
  }, [jobConfig.config.process]);

  const taggedSampleArr: Record<string, any>[] | null = useMemo(() => {
    if (!modelArch) return null;
    if (!modelArch.sampleTags) return null;
    if (!jobConfig.config.process[0].sample.samples) return null;
    let sampleArr: any[] = [];
    for (let i = 0; i < jobConfig.config.process[0].sample.samples.length; i++) {
      const taggedPrompt = jobConfig.config.process[0].sample.samples[i].prompt;
      const tagsObj = tagsToObj(taggedPrompt);
      sampleArr.push(tagsObj);
    }
    return sampleArr;
  }, [modelArch, jobConfig.config.process[0].sample.samples]);

  const modelArchTagSections: SampleTags[] | null = useMemo(() => {
    if (!modelArch?.sampleTags) return null;
    const maxPerGroup = 5;
    let sections: SampleTags[] = [];
    let subSection: SampleTags = {};
    for (const [tagKey, tag] of Object.entries(modelArch.sampleTags)) {
      if ((tag.full && Object.keys(subSection).length > 0) || Object.keys(subSection).length >= maxPerGroup) {
        // reset the sub section build if the next tag is full or max per group is reached
        sections.push(subSection);
        subSection = {};
      }
      subSection[tagKey] = tag;
      if (tag.full) {
        // if the tag is full, push the section immediately and reset the sub section build
        sections.push(subSection);
        subSection = {};
      }
    }
    if (Object.keys(subSection).length > 0) {
      sections.push(subSection);
    }
    return sections.length > 0 ? sections : null;
  }, [modelArch]);

  const numTopCards = useMemo(() => {
    let count = 4; // job settings, model config, target config, save config
    if (modelArch?.additionalSections?.includes('model.multistage')) {
      count += 1; // add multistage card
    }
    if (!disableSections.includes('model.quantize')) {
      count += 1; // add quantization card
    }
    if (!disableSections.includes('slider')) {
      count += 1; // add slider card
    }
    return count;
  }, [modelArch, disableSections]);

  let topBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 xl:grid-cols-4 gap-6';

  if (numTopCards == 5) {
    topBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5 gap-6';
  }
  if (numTopCards == 6) {
    topBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-3 2xl:grid-cols-6 gap-6';
  }

  const numTrainingCols = useMemo(() => {
    let count = 4;
    if (!disableSections.includes('train.diff_output_preservation')) {
      count += 1;
    }
    return count;
  }, [disableSections]);

  let trainingBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6';

  if (numTrainingCols == 5) {
    trainingBarClass = 'grid grid-cols-1 md:grid-cols-3 lg:grid-cols-5 gap-6';
  }

  const transformerQuantizationOptions: GroupedSelectOption[] | SelectOption[] = useMemo(() => {
    const hasARA = modelArch?.accuracyRecoveryAdapters && Object.keys(modelArch.accuracyRecoveryAdapters).length > 0;
    if (!hasARA) {
      return quantizationOptions;
    }
    let newQuantizationOptions = [
      {
        label: 'Standard',
        options: [quantizationOptions[0], quantizationOptions[1]],
      },
    ];

    // add ARAs if they exist for the model
    let ARAs: SelectOption[] = [];
    if (modelArch.accuracyRecoveryAdapters) {
      for (const [label, value] of Object.entries(modelArch.accuracyRecoveryAdapters)) {
        ARAs.push({ value, label });
      }
    }
    if (ARAs.length > 0) {
      newQuantizationOptions.push({
        label: 'Accuracy Recovery Adapters',
        options: ARAs,
      });
    }

    let additionalQuantizationOptions: SelectOption[] = [];
    // add the quantization options if they are not already included
    for (let i = 2; i < quantizationOptions.length; i++) {
      const option = quantizationOptions[i];
      additionalQuantizationOptions.push(option);
    }
    if (additionalQuantizationOptions.length > 0) {
      newQuantizationOptions.push({
        label: 'Additional Quantization Options',
        options: additionalQuantizationOptions,
      });
    }
    return newQuantizationOptions;
  }, [modelArch]);

  const showGPUSelect = !isMac();

  const validationConfig = jobConfig.config.process[0].train.validation_config;

  let numDatasetCols = 4;
  let numSampleTopCols = 4;
  let datasetStyleClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6';
  let sampleTopStyleClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6';
  if (isVideoModel) {
    numSampleTopCols += 1;
  }
  if (isAudioModel) {
    numDatasetCols -= 1;
    numSampleTopCols -= 1;
  }
  if (isLlmModel) {
    numSampleTopCols -= 1;
  }
  if (numDatasetCols == 3) {
    datasetStyleClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6';
  }
  if (numSampleTopCols == 5) {
    sampleTopStyleClass = 'grid grid-cols-1 md:grid-cols-3 lg:grid-cols-5 gap-6';
  }
  if (numSampleTopCols == 3) {
    sampleTopStyleClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6';
  }
  return (
    <>
      <form
        onSubmit={handleSubmit}
        className={`space-y-8 relative ${isLoading ? 'pointer-events-none opacity-50' : ''}`}
      >
        {isLoading && (
          <div className="absolute inset-0 z-50 flex items-center justify-center">
            <div className="flex flex-col items-center gap-3">
              <div className="h-8 w-8 animate-spin rounded-full border-4 border-gray-400 border-t-blue-500" />
              <span className="text-sm text-gray-400">Loading...</span>
            </div>
          </div>
        )}
        <div className={topBarClass}>
          <Card title="Job">
            <TextInput
              label="Training Name"
              value={jobConfig.config.name}
              docKey="config.name"
              onChange={value => setJobConfig(value, 'config.name')}
              placeholder="Enter training name"
              disabled={runId !== null}
              required
            />
            {showGPUSelect && (
              <SelectInput
                label="GPU ID"
                value={`${gpuIDs}`}
                docKey="gpuids"
                onChange={value => setGpuIDs(value)}
                options={gpuList.map((gpu: any) => ({ value: `${gpu.index}`, label: `GPU #${gpu.index}` }))}
              />
            )}
            {disableSections.includes('trigger_word') ? null : (
              <TextInput
                label="Trigger Word"
                value={jobConfig.config.process[0].trigger_word || ''}
                docKey="config.process[0].trigger_word"
                onChange={(value: string | null) => {
                  if (value?.trim() === '') {
                    value = null;
                  }
                  setJobConfig(value, 'config.process[0].trigger_word');
                }}
                placeholder="Optional if per-dataset Trigger Words are set"
              />
            )}
          </Card>

          {/* Model Configuration Section */}
          <Card title="Model">
            <SelectInput
              label="Model Architecture"
              value={jobConfig.config.process[0].model.arch}
              onChange={value => {
                handleModelArchChange(modelArchs, jobConfig.config.process[0].model.arch, value, jobConfig, setJobConfig);
              }}
              options={groupedModelOptions}
            />
            <TextInput
              label="Name or Path"
              value={jobConfig.config.process[0].model.name_or_path}
              docKey="config.process[0].model.name_or_path"
              onChange={(value: string | null) => {
                if (value?.trim() === '') {
                  value = null;
                }
                setJobConfig(value, 'config.process[0].model.name_or_path');
              }}
              placeholder=""
              required
            />
            {modelArch?.additionalSections?.includes('model.model_kwargs.instruction') && (
              <TextAreaInput
                label="LLM Prompt"
                className="pt-2"
                rows={2}
                docKey="model.model_kwargs.instruction"
                value={jobConfig.config.process[0].model.model_kwargs?.instruction ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.instruction')}
                placeholder="Describe this in detail."
                required
              />
            )}
            {modelArch?.additionalSections?.includes('model.assistant_lora_path') && (
              <TextInput
                label="Training Adapter Path"
                value={jobConfig.config.process[0].model.assistant_lora_path ?? ''}
                docKey="config.process[0].model.assistant_lora_path"
                onChange={(value: string | undefined) => {
                  if (value?.trim() === '') {
                    value = undefined;
                  }
                  setJobConfig(value, 'config.process[0].model.assistant_lora_path');
                }}
                placeholder=""
              />
            )}
            {modelArch?.additionalSections?.includes('model.unconditional_lora_path') && (
              <TextInput
                label="Unconditional Adapter Path"
                value={jobConfig.config.process[0].model.unconditional_lora_path ?? ''}
                docKey="config.process[0].model.unconditional_lora_path"
                onChange={(value: string | undefined) => {
                  if (value?.trim() === '') {
                    value = undefined;
                  }
                  setJobConfig(value, 'config.process[0].model.unconditional_lora_path');
                }}
                placeholder=""
              />
            )}
            {modelArch?.customModelSelectOptions?.map(customOption =>
              customOption.type === 'checkbox' ? (
                <Checkbox
                  key={customOption.label}
                  label={customOption.label}
                  checked={customOption.getValue(jobConfig)}
                  doc={customOption.doc}
                  onChange={value => customOption.onChange(value, jobConfig, setJobConfig)}
                />
              ) : (
                <SelectInput
                  key={customOption.label}
                  label={customOption.label}
                  value={customOption.getValue(jobConfig) ?? ''}
                  doc={customOption.doc}
                  onChange={value => customOption.onChange(value, jobConfig, setJobConfig)}
                  options={customOption.options}
                />
              ),
            )}
            {modelArch?.modelNotes && (
              <div className="pt-2">
                <button
                  type="button"
                  onClick={() => {
                    const gateUrl = modelArch.gateUrl as string;
                    openDoc({
                      title: `Notes - ${modelArch.label}`,
                      description: <div className="space-y-3">{modelArch.modelNotes}</div>,
                    });
                  }}
                  className="w-full flex items-center gap-2 rounded-md bg-blue-950/60 border border-blue-800 px-3 py-2 text-sm text-blue-200 hover:bg-blue-900/60 text-left"
                >
                  <Info className="w-4 h-4 shrink-0 text-blue-400" />
                  <span>Model notes</span>
                </button>
              </div>
            )}
            {modelArch?.gateUrl && (
              <div className="pt-2">
                <button
                  type="button"
                  onClick={() => {
                    const gateUrl = modelArch.gateUrl as string;
                    openDoc({
                      title: 'Gated Model',
                      description: (
                        <div className="space-y-3">
                          <p>
                            This model is gated on Huggingface. Before you can use it, you will need to accept the model
                            terms on the model page:
                          </p>
                          <p>
                            <a
                              href={gateUrl}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-blue-400 hover:text-blue-300 underline"
                            >
                              {gateUrl}
                            </a>
                          </p>
                          <p>
                            You will also need to create a Huggingface{' '}
                            <a
                              href="https://huggingface.co/settings/tokens"
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-blue-400 hover:text-blue-300 underline"
                            >
                              read token
                            </a>{' '}
                            and add it on the{' '}
                            <a href="/settings" className="text-blue-400 hover:text-blue-300 underline">
                              settings page
                            </a>
                            .
                          </p>
                        </div>
                      ),
                    });
                  }}
                  className="w-full flex items-center gap-2 rounded-md bg-yellow-950/60 border border-yellow-800 px-3 py-2 text-sm text-yellow-200 hover:bg-yellow-900/60 text-left"
                >
                  <Info className="w-4 h-4 shrink-0 text-yellow-400" />
                  <span>
                    Gated model. <span className="underline">Learn more.</span>
                  </span>
                </button>
              </div>
            )}
            {modelArch?.additionalSections?.includes('model.low_vram') && (
              <FormGroup label="Options">
                <Checkbox
                  label="Low VRAM"
                  checked={jobConfig.config.process[0].model.low_vram}
                  onChange={value => setJobConfig(value, 'config.process[0].model.low_vram')}
                />
              </FormGroup>
            )}
            {modelArch?.additionalSections?.includes('model.model_kwargs.kv_cache') && (
              <Checkbox
                label="KV Cache"
                docKey="model.model_kwargs.kv_cache"
                checked={jobConfig.config.process[0].model.model_kwargs.kv_cache || false}
                onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.kv_cache')}
              />
            )}
            {modelArch?.additionalSections?.includes('model.qie.match_target_res') && (
              <Checkbox
                label="Match Target Res"
                docKey="model.qie.match_target_res"
                checked={jobConfig.config.process[0].model.model_kwargs.match_target_res}
                onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.match_target_res')}
              />
            )}
            {modelArch?.additionalSections?.includes('model.layer_offloading') && !isMac() && (
              <>
                <Checkbox
                  label={
                    <>
                      Layer Offloading <IoFlaskSharp className="inline text-yellow-500" name="Experimental" />{' '}
                    </>
                  }
                  checked={jobConfig.config.process[0].model.layer_offloading || false}
                  onChange={value => setJobConfig(value, 'config.process[0].model.layer_offloading')}
                  docKey="model.layer_offloading"
                />
                {jobConfig.config.process[0].model.layer_offloading && (
                  <div className="pt-2">
                    <SliderInput
                      label="Transformer Offload %"
                      value={Math.round(
                        (jobConfig.config.process[0].model.layer_offloading_transformer_percent ?? 1) * 100,
                      )}
                      onChange={value =>
                        setJobConfig(value * 0.01, 'config.process[0].model.layer_offloading_transformer_percent')
                      }
                      min={0}
                      max={100}
                      step={1}
                    />
                    <SliderInput
                      label="Text Encoder Offload %"
                      value={Math.round(
                        (jobConfig.config.process[0].model.layer_offloading_text_encoder_percent ?? 1) * 100,
                      )}
                      onChange={value =>
                        setJobConfig(value * 0.01, 'config.process[0].model.layer_offloading_text_encoder_percent')
                      }
                      min={0}
                      max={100}
                      step={1}
                    />
                  </div>
                )}
              </>
            )}
          </Card>
          {disableSections.includes('model.quantize') ? null : (
            <Card title="Quantize / Compile">
              <SelectInput
                label="Transformer"
                value={jobConfig.config.process[0].model.quantize ? jobConfig.config.process[0].model.qtype : ''}
                onChange={value => {
                  if (value === '') {
                    setJobConfig(false, 'config.process[0].model.quantize');
                    value = defaultQtype;
                  } else {
                    setJobConfig(true, 'config.process[0].model.quantize');
                  }
                  setJobConfig(value, 'config.process[0].model.qtype');
                }}
                options={transformerQuantizationOptions}
              />
              {!disableSections.includes('model.quantize_te') && !isLlmModel && (
                <SelectInput
                  label="Text Encoder"
                  value={
                    jobConfig.config.process[0].model.quantize_te ? jobConfig.config.process[0].model.qtype_te : ''
                  }
                  onChange={value => {
                    if (value === '') {
                      setJobConfig(false, 'config.process[0].model.quantize_te');
                      value = defaultQtype;
                    } else {
                      setJobConfig(true, 'config.process[0].model.quantize_te');
                    }
                    setJobConfig(value, 'config.process[0].model.qtype_te');
                  }}
                  options={quantizationOptions}
                />
              )}
              {!isLlmModel && (
                <>
                  <FormGroup label="Compile Options">
                    <></>
                  </FormGroup>
                  <Checkbox
                    label="Compile Model"
                    checked={jobConfig.config.process[0].model.compile || false}
                    onChange={value => {
                      setJobConfig(value, 'config.process[0].model.compile');
                      if (value) {
                        for (const key in defaultCompileOptions) {
                          setJobConfig((defaultCompileOptions as any)[key], `config.process[0].model.${key}`);
                        }
                      } else {
                        for (const key in defaultCompileOptions) {
                          setJobConfig(undefined, `config.process[0].model.${key}`);
                        }
                      }
                    }}
                  />
                </>
              )}
            </Card>
          )}
          {modelArch?.additionalSections?.includes('model.multistage') && (
            <Card title="Multistage">
              <FormGroup label="Stages to Train" docKey={'model.multistage'}>
                <Checkbox
                  label="High Noise"
                  checked={jobConfig.config.process[0].model.model_kwargs?.train_high_noise || false}
                  onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.train_high_noise')}
                />
                <Checkbox
                  label="Low Noise"
                  checked={jobConfig.config.process[0].model.model_kwargs?.train_low_noise || false}
                  onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.train_low_noise')}
                />
              </FormGroup>
              <NumberInput
                label="Switch Every"
                value={jobConfig.config.process[0].train.switch_boundary_every}
                onChange={value => setJobConfig(value, 'config.process[0].train.switch_boundary_every')}
                placeholder="eg. 1"
                docKey={'train.switch_boundary_every'}
                min={1}
                required
              />
            </Card>
          )}
          <Card title="Target">
            <SelectInput
              label="Target Type"
              value={jobConfig.config.process[0].network?.type ?? 'lora'}
              onChange={value => setJobConfig(value, 'config.process[0].network.type')}
              options={[
                { value: 'lora', label: 'LoRA' },
                { value: 'lokr', label: 'LoKr' },
              ]}
            />
            {jobConfig.config.process[0].network?.type == 'lokr' && (
              <SelectInput
                label="LoKr Factor"
                value={`${jobConfig.config.process[0].network?.lokr_factor ?? -1}`}
                onChange={value => setJobConfig(parseInt(value), 'config.process[0].network.lokr_factor')}
                options={[
                  { value: '-1', label: 'Auto' },
                  { value: '4', label: '4' },
                  { value: '8', label: '8' },
                  { value: '16', label: '16' },
                  { value: '32', label: '32' },
                ]}
              />
            )}
            {jobConfig.config.process[0].network?.type == 'lora' && (
              <>
                <NumberInput
                  label="Linear Rank"
                  value={jobConfig.config.process[0].network.linear}
                  onChange={value => {
                    console.log('onChange', value);
                    setJobConfig(value, 'config.process[0].network.linear');
                    setJobConfig(value, 'config.process[0].network.linear_alpha');
                  }}
                  placeholder="eg. 16"
                  min={0}
                  max={1024}
                  required
                />
                {disableSections.includes('network.conv') ? null : (
                  <NumberInput
                    label="Conv Rank"
                    value={jobConfig.config.process[0].network.conv}
                    onChange={value => {
                      console.log('onChange', value);
                      setJobConfig(value, 'config.process[0].network.conv');
                      setJobConfig(value, 'config.process[0].network.conv_alpha');
                    }}
                    placeholder="eg. 16"
                    min={0}
                    max={1024}
                  />
                )}
              </>
            )}
          </Card>
          {!disableSections.includes('slider') && (
            <Card title="Slider">
              <TextInput
                label="Target Class"
                className=""
                value={jobConfig.config.process[0].slider?.target_class ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].slider.target_class')}
                placeholder="eg. person"
              />
              <TextInput
                label="Positive Prompt"
                className=""
                value={jobConfig.config.process[0].slider?.positive_prompt ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].slider.positive_prompt')}
                placeholder="eg. person who is happy"
              />
              <TextInput
                label="Negative Prompt"
                className=""
                value={jobConfig.config.process[0].slider?.negative_prompt ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].slider.negative_prompt')}
                placeholder="eg. person who is sad"
              />
              <TextInput
                label="Anchor Class"
                className=""
                value={jobConfig.config.process[0].slider?.anchor_class ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].slider.anchor_class')}
                placeholder=""
              />
            </Card>
          )}
          <Card title="Save">
            <SelectInput
              label="Data Type"
              value={jobConfig.config.process[0].save.dtype}
              onChange={value => setJobConfig(value, 'config.process[0].save.dtype')}
              options={[
                { value: 'bf16', label: 'BF16' },
                { value: 'fp16', label: 'FP16' },
                { value: 'fp32', label: 'FP32' },
              ]}
            />
            <NumberInput
              label="Save Every"
              value={jobConfig.config.process[0].save.save_every}
              onChange={value => setJobConfig(value, 'config.process[0].save.save_every')}
              placeholder="eg. 250"
              min={1}
              required
            />
            <NumberInput
              label="Max Step Saves to Keep"
              value={jobConfig.config.process[0].save.max_step_saves_to_keep}
              onChange={value => setJobConfig(value, 'config.process[0].save.max_step_saves_to_keep')}
              placeholder="eg. 4"
              min={1}
              required
            />
          </Card>
        </div>
        <div>
          <Card title="Training">
            <div className={trainingBarClass}>
              <div>
                <NumberInput
                  label="Batch Size"
                  value={jobConfig.config.process[0].train.batch_size}
                  onChange={value => setJobConfig(value, 'config.process[0].train.batch_size')}
                  placeholder="eg. 4"
                  min={1}
                  required
                />
                <NumberInput
                  label="Gradient Accumulation"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.gradient_accumulation}
                  onChange={value => setJobConfig(value, 'config.process[0].train.gradient_accumulation')}
                  placeholder="eg. 1"
                  min={1}
                  required
                />
                <NumberInput
                  label="Steps"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.steps}
                  onChange={value => setJobConfig(value, 'config.process[0].train.steps')}
                  placeholder="eg. 2000"
                  min={1}
                  required
                />
              </div>
              <div>
                <SelectInput
                  label="Optimizer"
                  value={jobConfig.config.process[0].train.optimizer}
                  onChange={value => setJobConfig(value, 'config.process[0].train.optimizer')}
                  options={[
                    { value: 'adafactor', label: 'Adafactor' },
                    { value: 'adam', label: 'Adam' },
                    { value: 'adamw', label: 'AdamW' },
                    { value: 'adamw8bit', label: 'AdamW8Bit' },
                    { value: 'automagic', label: 'Automagic' },
                    { value: 'automagic2', label: 'Automagic v2' },
                    { value: 'automagic3', label: 'Automagic v3' },
                    { value: 'prodigyopt', label: 'Prodigy' },
                    { value: 'prodigy8bit', label: 'Prodigy8Bit' },
                  ]}
                />
                <NumberInput
                  label="Learning Rate"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.lr}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr')}
                  placeholder="eg. 0.0001"
                  min={0}
                  required
                />
                <NumberInput
                  label="Weight Decay"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.optimizer_params.weight_decay}
                  onChange={value => setJobConfig(value, 'config.process[0].train.optimizer_params.weight_decay')}
                  placeholder="eg. 0.0001"
                  min={0}
                  required
                />
              </div>
              {!isLlmModel && (
                <div>
                  {disableSections.includes('train.timestep_type') ? null : (
                    <SelectInput
                      label="Timestep Type"
                      value={jobConfig.config.process[0].train.timestep_type}
                      disabled={disableSections.includes('train.timestep_type') || false}
                      onChange={value => setJobConfig(value, 'config.process[0].train.timestep_type')}
                      options={[
                        { value: 'sigmoid', label: 'Sigmoid' },
                        { value: 'linear', label: 'Linear' },
                        { value: 'shift', label: 'Shift' },
                        { value: 'weighted', label: 'Weighted' },
                      ]}
                    />
                  )}
                  <SelectInput
                    label="Timestep Bias"
                    className="pt-2"
                    value={jobConfig.config.process[0].train.content_or_style}
                    onChange={value => setJobConfig(value, 'config.process[0].train.content_or_style')}
                    options={[
                      { value: 'balanced', label: 'Balanced' },
                      { value: 'content', label: 'High Noise' },
                      { value: 'style', label: 'Low Noise' },
                    ]}
                  />
                  <SelectInput
                    label="Loss Type"
                    className="pt-2"
                    value={jobConfig.config.process[0].train.loss_type}
                    onChange={value => setJobConfig(value, 'config.process[0].train.loss_type')}
                    options={[
                      { value: 'mse', label: 'Mean Squared Error' },
                      { value: 'mae', label: 'Mean Absolute Error' },
                      { value: 'wavelet', label: 'Wavelet' },
                      { value: 'stepped', label: 'Stepped Recovery' },
                    ]}
                  />
                  {modelArch?.additionalSections?.includes('train.audio_loss_multiplier') && (
                    <NumberInput
                      label="Audio Loss Multiplier"
                      className="pt-2"
                      value={jobConfig.config.process[0].train.audio_loss_multiplier ?? 1.0}
                      onChange={value => setJobConfig(value, 'config.process[0].train.audio_loss_multiplier')}
                      placeholder="eg. 1.0"
                      docKey={'train.audio_loss_multiplier'}
                      min={0}
                    />
                  )}
                </div>
              )}
              <div>
                <FormGroup label="EMA (Exponential Moving Average)">
                  <Checkbox
                    label="Use EMA"
                    className="pt-1"
                    checked={jobConfig.config.process[0].train.ema_config?.use_ema || false}
                    onChange={value => setJobConfig(value, 'config.process[0].train.ema_config.use_ema')}
                  />
                </FormGroup>
                {jobConfig.config.process[0].train.ema_config?.use_ema && (
                  <NumberInput
                    label="EMA Decay"
                    className="pt-2"
                    value={jobConfig.config.process[0].train.ema_config?.ema_decay as number}
                    onChange={value => setJobConfig(value, 'config.process[0].train.ema_config.ema_decay')}
                    placeholder="eg. 0.99"
                    min={0}
                  />
                )}

                {!isLlmModel && (
                  <FormGroup label="Text Encoder Optimizations" className="pt-2">
                    {!disableSections.includes('train.unload_text_encoder') && (
                      <Checkbox
                        label="Unload TE"
                        checked={jobConfig.config.process[0].train.unload_text_encoder || false}
                        docKey={'train.unload_text_encoder'}
                        onChange={value => {
                          setJobConfig(value, 'config.process[0].train.unload_text_encoder');
                          if (value) {
                            setJobConfig(false, 'config.process[0].train.cache_text_embeddings');
                          }
                        }}
                      />
                    )}
                    <Checkbox
                      label="Cache Text Embeddings"
                      checked={jobConfig.config.process[0].train.cache_text_embeddings || false}
                      docKey={'train.cache_text_embeddings'}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.cache_text_embeddings');
                        if (value) {
                          setJobConfig(false, 'config.process[0].train.unload_text_encoder');
                        }
                      }}
                    />
                  </FormGroup>
                )}
              </div>
              <div>
                {disableSections.includes('train.diff_output_preservation') ||
                disableSections.includes('train.blank_prompt_preservation') ? null : (
                  <FormGroup label="Regularization">
                    <></>
                  </FormGroup>
                )}
                {disableSections.includes('train.diff_output_preservation') ? null : (
                  <>
                    <Checkbox
                      label="Differential Output Preservation"
                      docKey={'train.diff_output_preservation'}
                      className="pt-1"
                      checked={jobConfig.config.process[0].train.diff_output_preservation || false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.diff_output_preservation');
                        if (value && jobConfig.config.process[0].train.blank_prompt_preservation) {
                          // only one can be enabled at a time
                          setJobConfig(false, 'config.process[0].train.blank_prompt_preservation');
                        }
                      }}
                    />
                    {jobConfig.config.process[0].train.diff_output_preservation && (
                      <>
                        <NumberInput
                          label="DOP Loss Multiplier"
                          className="pt-2"
                          value={jobConfig.config.process[0].train.diff_output_preservation_multiplier as number}
                          onChange={value =>
                            setJobConfig(value, 'config.process[0].train.diff_output_preservation_multiplier')
                          }
                          placeholder="eg. 1.0"
                          min={0}
                        />
                        <TextInput
                          label="DOP Preservation Class"
                          className="pt-2 pb-4"
                          value={jobConfig.config.process[0].train.diff_output_preservation_class as string}
                          onChange={value =>
                            setJobConfig(value, 'config.process[0].train.diff_output_preservation_class')
                          }
                          placeholder="eg. woman"
                        />
                      </>
                    )}
                  </>
                )}
                {disableSections.includes('train.blank_prompt_preservation') ? null : (
                  <>
                    <Checkbox
                      label="Blank Prompt Preservation"
                      docKey={'train.blank_prompt_preservation'}
                      className="pt-1"
                      checked={jobConfig.config.process[0].train.blank_prompt_preservation || false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.blank_prompt_preservation');
                        if (value && jobConfig.config.process[0].train.diff_output_preservation) {
                          // only one can be enabled at a time
                          setJobConfig(false, 'config.process[0].train.diff_output_preservation');
                        }
                      }}
                    />
                    {jobConfig.config.process[0].train.blank_prompt_preservation && (
                      <>
                        <NumberInput
                          label="BPP Loss Multiplier"
                          className="pt-2"
                          value={
                            (jobConfig.config.process[0].train.blank_prompt_preservation_multiplier as number) || 1.0
                          }
                          onChange={value =>
                            setJobConfig(value, 'config.process[0].train.blank_prompt_preservation_multiplier')
                          }
                          placeholder="eg. 1.0"
                          min={0}
                        />
                      </>
                    )}
                  </>
                )}
                {!isLlmModel && (
                  <FormGroup label="Other" className="pt-2">
                    <>
                      <Checkbox
                        label="Contrastive Guidance Loss"
                        docKey={'train.do_guidance_loss'}
                        className="pt-1"
                        checked={jobConfig.config.process[0].train.do_guidance_loss || false}
                        onChange={value => {
                          if (value) {
                            setJobConfig(true, 'config.process[0].train.do_guidance_loss');
                            if (!jobConfig.config.process[0].train.guidance_loss_target) {
                              setJobConfig(4.0, 'config.process[0].train.guidance_loss_target');
                            }
                          } else {
                            setJobConfig(undefined, 'config.process[0].train.do_guidance_loss');
                            setJobConfig(undefined, 'config.process[0].train.guidance_loss_target');
                          }
                        }}
                      />
                      {jobConfig.config.process[0].train.do_guidance_loss && (
                        <>
                          <NumberInput
                            label="Guidance Loss Target"
                            docKey={'train.guidance_loss_target'}
                            value={(jobConfig.config.process[0].train.guidance_loss_target as number) || 4.0}
                            onChange={value => setJobConfig(value, 'config.process[0].train.guidance_loss_target')}
                            placeholder="eg. 3.0"
                            min={0}
                          />
                        </>
                      )}
                    </>
                  </FormGroup>
                )}
              </div>
            </div>
          </Card>
        </div>
        {!isLlmModel && !disableSections.includes('train.diff_output_preservation') && (
          <div>
            <Card
              title="Inverse DOP (Multi-Concept)"
              toggled={Boolean(jobConfig.config.process[0].train.inverse_dop)}
              onToggle={enabled => {
                if (enabled) {
                  const trainCfg = jobConfig.config.process[0].train as Record<string, any>;
                  setJobConfig(true, 'config.process[0].train.inverse_dop');
                  for (const [key, defaultVal] of Object.entries(defaultInverseDOPFields)) {
                    if (key !== 'inverse_dop' && trainCfg[key] === undefined) {
                      setJobConfig(defaultVal, `config.process[0].train.${key}`);
                    }
                  }
                } else {
                  for (const key of Object.keys(defaultInverseDOPFields)) {
                    setJobConfig(undefined, `config.process[0].train.${key}`);
                  }
                }
              }}
            >
              {jobConfig.config.process[0].train.inverse_dop &&
                (() => {
                  const trainCfg = jobConfig.config.process[0].train;
                  const invTeacher = trainCfg.inverse_dop_teacher_source || 'ema';
                  const invMode = trainCfg.inverse_dop_mode || 'margin_repulsion';
                  const hasTrainTextEncoderWarning = Boolean(trainCfg.train_text_encoder);
                  const hasMissingEmaWarning = invTeacher === 'ema' && !trainCfg.ema_config?.use_ema;
                  const hasLoraPreserveWarning =
                    Boolean(trainCfg.inverse_dop_preserve_negative) && invTeacher === 'lora';
                  const hasNoPeersWarning = !resolvedConceptPeers.some(p => p.peers.length > 0);
                  const conceptBatchMode =
                    trainCfg.inverse_dop_balanced_batches === false
                      ? 'standard'
                      : trainCfg.inverse_dop_batch_mode || 'balanced';
                  const balancedBatches = conceptBatchMode !== 'standard';
                  const roundRobinBatches = conceptBatchMode === 'round_robin';
                  const nonRegDatasets = jobConfig.config.process[0].datasets.filter(ds => !ds.is_reg);
                  const globalTrigger = jobConfig.config.process[0].trigger_word?.trim() || '';
                  const logicalConceptIds = new Set(
                    nonRegDatasets.map((ds, idx) =>
                      (
                        ds.trigger_word ||
                        ds.default_caption ||
                        globalTrigger ||
                        ds.rotation_dataset_id ||
                        ds.rotation_group ||
                        ds.name ||
                        `dataset_${idx}`
                      ).trim(),
                    ),
                  );
                  const resolutionSignatures = new Set(
                    nonRegDatasets.map(ds => JSON.stringify([...(ds.resolution || [])].sort((a, b) => a - b))),
                  );
                  const hasResolutionMismatch = conceptBatchMode === 'balanced' && resolutionSignatures.size > 1;
                  const hasAnyWarning =
                    hasTrainTextEncoderWarning ||
                    hasMissingEmaWarning ||
                    hasLoraPreserveWarning ||
                    hasNoPeersWarning ||
                    hasResolutionMismatch;
                  const invDoc = getDoc('train.inverse_dop');

                  return (
                    <div className="space-y-4">
                      {hasAnyWarning && (
                        <div className="rounded-lg border border-amber-500/40 bg-amber-950/30 p-3 text-xs text-amber-200 space-y-2">
                          {hasTrainTextEncoderWarning && (
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="flex items-center gap-2">
                                <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                                Inverse DOP is incompatible with Train Text Encoder.
                              </span>
                              <button
                                type="button"
                                onClick={() => setJobConfig(false, 'config.process[0].train.train_text_encoder')}
                                className="px-2 py-1 rounded bg-amber-600/30 hover:bg-amber-600/50 text-amber-100 border border-amber-500/40 transition-colors"
                              >
                                Disable Train Text Encoder
                              </button>
                            </div>
                          )}
                          {hasMissingEmaWarning && (
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="flex items-center gap-2">
                                <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                                EMA teacher source requires Use EMA to be enabled.
                              </span>
                              <button
                                type="button"
                                onClick={() => {
                                  setJobConfig(true, 'config.process[0].train.ema_config.use_ema');
                                  if (!trainCfg.ema_config?.ema_decay) {
                                    setJobConfig(0.99, 'config.process[0].train.ema_config.ema_decay');
                                  }
                                }}
                                className="px-2 py-1 rounded bg-amber-600/30 hover:bg-amber-600/50 text-amber-100 border border-amber-500/40 transition-colors"
                              >
                                Enable EMA (0.99)
                              </button>
                            </div>
                          )}
                          {hasLoraPreserveWarning && (
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="flex items-center gap-2">
                                <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                                Preserve Negative Peer cannot use Current LoRA as the teacher source.
                              </span>
                              <button
                                type="button"
                                onClick={() =>
                                  setJobConfig(false, 'config.process[0].train.inverse_dop_preserve_negative')
                                }
                                className="px-2 py-1 rounded bg-amber-600/30 hover:bg-amber-600/50 text-amber-100 border border-amber-500/40 transition-colors"
                              >
                                Disable Preserve Peer
                              </button>
                            </div>
                          )}
                          {hasNoPeersWarning && (
                            <div className="flex items-center gap-2">
                              <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                              <span>
                                No peer tokens resolved yet. Configure at least two non-regularization datasets with
                                Trigger Words / Default Captions, or specify Global / Custom Peer Tokens.
                              </span>
                            </div>
                          )}
                          {hasResolutionMismatch && (
                            <div className="flex items-center gap-2">
                              <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                              <span>
                                Character datasets use different configured resolutions. Balanced batches work best
                                when every character uses the same resolution and similar aspect-ratio coverage.
                              </span>
                            </div>
                          )}
                        </div>
                      )}

                      {balancedBatches && (
                        <div className="rounded-lg border border-blue-500/30 bg-blue-950/20 p-3 text-xs text-blue-100">
                          Effective training batch size will be{' '}
                          <strong>{roundRobinBatches ? 1 : logicalConceptIds.size}</strong>:{' '}
                          {roundRobinBatches
                            ? 'one logical character per training step, cycling through the characters in order.'
                            : 'one item from each logical character in the same batch.'}{' '}
                          Each character contributes complete groups of{' '}
                          <strong>{trainCfg.inverse_dop_group_size ?? 24}</strong> source objects; unmatched extras stay
                          in the runtime reserve buffer. Equal-size character datasets are strongly recommended.
                        </div>
                      )}

                      <div className="bg-gray-900/70 border border-gray-800 rounded p-2.5 text-xs">
                        <div className="flex items-center justify-between gap-2 mb-2">
                          <span className="text-gray-400 font-medium uppercase tracking-wide">
                            Resolved Concept &amp; Peer Preview
                          </span>
                          {invDoc && (
                            <button
                              type="button"
                              onClick={() => openDoc(invDoc)}
                              className="inline-flex items-center gap-1 text-gray-400 hover:text-gray-200 transition-colors"
                            >
                              <Info className="w-3.5 h-3.5" />
                              <span>Docs</span>
                            </button>
                          )}
                        </div>
                        {resolvedConceptPeers.length === 0 ? (
                          <p className="text-gray-500">No non-regularization datasets configured.</p>
                        ) : (
                          <div className="flex flex-wrap gap-2">
                            {resolvedConceptPeers.map(item => (
                              <div
                                key={item.idx}
                                className="flex flex-wrap items-center gap-1.5 px-2 py-1 rounded bg-gray-950 border border-gray-800"
                              >
                                <span className="text-gray-400">{item.label}:</span>
                                <span className={item.conceptToken ? 'text-blue-300 font-medium' : 'text-gray-500'}>
                                  {item.conceptToken || '(no token)'}
                                </span>
                                {item.dopClass && (
                                  <span className="px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/20">
                                    IS {item.dopClass}
                                  </span>
                                )}
                                <span
                                  className={
                                    item.peers.length > 0
                                      ? 'px-1.5 py-0.5 rounded bg-rose-500/10 text-rose-300 border border-rose-500/20'
                                      : 'px-1.5 py-0.5 rounded bg-gray-800 text-gray-400'
                                  }
                                >
                                  NOT [{item.peers.length > 0 ? item.peers.join(', ') : 'none'}]
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                        <div>
                          <FormGroup label="Formulation">
                            <SelectInput
                              label="Inverse DOP Mode"
                              docKey="train.inverse_dop_mode"
                              value={invMode}
                              onChange={value => {
                                setJobConfig(value, 'config.process[0].train.inverse_dop_mode');
                                const curMargin = trainCfg.inverse_dop_margin ?? 0.25;
                                if (value !== 'orthogonal_delta' && curMargin <= 0) {
                                  setJobConfig(0.25, 'config.process[0].train.inverse_dop_margin');
                                } else if (value === 'orthogonal_delta' && curMargin >= 1) {
                                  setJobConfig(0.25, 'config.process[0].train.inverse_dop_margin');
                                }
                              }}
                              options={[
                                { value: 'margin_repulsion', label: 'Margin Repulsion' },
                                { value: 'orthogonal_delta', label: 'Orthogonal Delta' },
                                { value: 'negative_guidance_target', label: 'Negative Guidance Target' },
                              ]}
                            />
                            <NumberInput
                              label="Loss Multiplier"
                              className="pt-2"
                              value={trainCfg.inverse_dop_multiplier ?? 0.5}
                              onChange={value => {
                                if (value != null) {
                                  setJobConfig(value, 'config.process[0].train.inverse_dop_multiplier');
                                }
                              }}
                              min={0}
                            />
                            <NumberInput
                              label="Margin"
                              className="pt-2"
                              value={trainCfg.inverse_dop_margin ?? 0.25}
                              onChange={value => {
                                if (value != null) {
                                  setJobConfig(value, 'config.process[0].train.inverse_dop_margin');
                                }
                              }}
                              min={invMode === 'orthogonal_delta' ? -1 : 0.01}
                              max={invMode === 'orthogonal_delta' ? 0.99 : undefined}
                            />
                          </FormGroup>
                        </div>

                        <div>
                          <FormGroup label="Teacher &amp; Class Anchor">
                            <SelectInput
                              label="Peer Teacher Source"
                              docKey="train.inverse_dop_teacher_source"
                              value={invTeacher}
                              onChange={value => {
                                setJobConfig(value, 'config.process[0].train.inverse_dop_teacher_source');
                                if (value === 'lora' && trainCfg.inverse_dop_preserve_negative) {
                                  setJobConfig(false, 'config.process[0].train.inverse_dop_preserve_negative');
                                }
                              }}
                              options={[
                                { value: 'ema', label: 'EMA Weights (Recommended)' },
                                { value: 'periodic_snapshot', label: 'Periodic Snapshot' },
                                { value: 'base', label: 'Base Model' },
                                { value: 'lora', label: 'Current LoRA' },
                              ]}
                            />
                            {invTeacher === 'periodic_snapshot' && (
                              <NumberInput
                                label="Snapshot Every (Steps)"
                                className="pt-2"
                                value={trainCfg.inverse_dop_snapshot_every ?? 200}
                                onChange={value => {
                                  if (value != null) {
                                    setJobConfig(value, 'config.process[0].train.inverse_dop_snapshot_every');
                                  }
                                }}
                                min={1}
                              />
                            )}
                            <TextInput
                              label="Fallback DOP Class"
                              className="pt-2"
                              value={trainCfg.diff_output_preservation_class || ''}
                              onChange={value =>
                                setJobConfig(value, 'config.process[0].train.diff_output_preservation_class')
                              }
                              placeholder="eg. person, woman, man"
                            />
                          </FormGroup>
                        </div>

                        <div>
                          <FormGroup label="Gating &amp; Warmup">
                            <NumberInput
                              label="Start Step"
                              value={trainCfg.inverse_dop_start_step ?? 50}
                              onChange={value => {
                                if (value != null) {
                                  setJobConfig(value, 'config.process[0].train.inverse_dop_start_step');
                                }
                              }}
                              min={0}
                            />
                            <NumberInput
                              label="Peer Min Steps"
                              className="pt-2"
                              value={trainCfg.inverse_dop_peer_min_steps ?? 0}
                              onChange={value => {
                                if (value != null) {
                                  setJobConfig(value, 'config.process[0].train.inverse_dop_peer_min_steps');
                                }
                              }}
                              min={0}
                            />
                            <NumberInput
                              label="Min Delta Norm"
                              className="pt-2"
                              value={trainCfg.inverse_dop_min_delta_norm ?? 0.05}
                              onChange={value => {
                                if (value != null) {
                                  setJobConfig(value, 'config.process[0].train.inverse_dop_min_delta_norm');
                                }
                              }}
                              min={0}
                            />
                          </FormGroup>
                        </div>

                        <div>
                          <FormGroup label="Peers &amp; Retention">
                            <SelectInput
                              label="Character Training Schedule"
                              docKey="train.inverse_dop_batch_mode"
                              value={conceptBatchMode}
                              onChange={value => {
                                setJobConfig(value, 'config.process[0].train.inverse_dop_batch_mode');
                                setJobConfig(
                                  value !== 'standard',
                                  'config.process[0].train.inverse_dop_balanced_batches',
                                );
                              }}
                              options={[
                                { value: 'balanced', label: 'All Characters in Same Batch' },
                                { value: 'round_robin', label: 'One Character Per Step (Round Robin)' },
                                { value: 'standard', label: 'Standard Dataset Sampling' },
                              ]}
                            />
                            {balancedBatches && (
                              <NumberInput
                                label="Objects Per Rotation Group"
                                className="pt-2"
                                value={trainCfg.inverse_dop_group_size ?? 24}
                                onChange={value => {
                                  if (value != null) {
                                    setJobConfig(value, 'config.process[0].train.inverse_dop_group_size');
                                  }
                                }}
                                min={1}
                              />
                            )}
                            <Checkbox
                              label="Auto-Discover Peers"
                              className="pt-2"
                              checked={trainCfg.inverse_dop_auto_peers ?? true}
                              onChange={value => setJobConfig(value, 'config.process[0].train.inverse_dop_auto_peers')}
                            />
                            <TokenListInput
                              label="Global Extra Peer Tokens"
                              className="pt-2"
                              value={trainCfg.inverse_dop_tokens}
                              onChange={tokens => setJobConfig(tokens, 'config.process[0].train.inverse_dop_tokens')}
                              placeholder="Optional comma-separated tokens"
                            />
                            <Checkbox
                              label="Preserve Negative Peer"
                              docKey="train.inverse_dop_preserve_negative"
                              className="pt-2"
                              checked={Boolean(trainCfg.inverse_dop_preserve_negative)}
                              disabled={invTeacher === 'lora'}
                              onChange={value =>
                                setJobConfig(value, 'config.process[0].train.inverse_dop_preserve_negative')
                              }
                            />
                            {trainCfg.inverse_dop_preserve_negative && (
                              <>
                                <NumberInput
                                  label="Preserve Multiplier"
                                  className="pt-2"
                                  value={trainCfg.inverse_dop_preserve_multiplier ?? 0.5}
                                  onChange={value => {
                                    if (value != null) {
                                      setJobConfig(value, 'config.process[0].train.inverse_dop_preserve_multiplier');
                                    }
                                  }}
                                  min={0}
                                />
                                <NumberInput
                                  label="Preserve Probability"
                                  className="pt-2"
                                  value={trainCfg.inverse_dop_preserve_prob ?? 1.0}
                                  onChange={value => {
                                    if (value != null) {
                                      setJobConfig(value, 'config.process[0].train.inverse_dop_preserve_prob');
                                    }
                                  }}
                                  min={0}
                                  max={1}
                                />
                              </>
                            )}
                          </FormGroup>
                        </div>
                      </div>
                    </div>
                  );
                })()}
            </Card>
          </div>
        )}
        <div>
          {!isLlmModel && (
            <Card
              title="Validation"
              toggled={!!validationConfig}
              onToggle={value => {
                if (value) {
                  setJobConfig(
                    {
                      validation_items: [{ image_path: '', prompt: '' }],
                      resolution: 1024,
                      validate_every_n_steps: 1,
                      validation_sigmas: [0.5],
                    },
                    'config.process[0].train.validation_config',
                  );
                } else {
                  setJobConfig(undefined, 'config.process[0].train.validation_config');
                }
              }}
            >
              {validationConfig && (
                <>
                  <p className="text-sm text-gray-400 mb-4">
                    Validation runs a stable loss check on a fixed set of images. Each image is encoded once at startup
                    and predicted at the selected sigmas with fixed seeds, so the result is always deterministic and
                    comparable across the run. The average loss is logged as val/loss every time validation runs. The
                    images need to match the concept of your dataset, but{' '}
                    <span className="font-bold text-gray-300">do not include the validation images in the dataset</span>
                    . They must be images containing the concept you want to train, but not an image trained on.
                  </p>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                    <NumberInput
                      label="Validate Every"
                      value={validationConfig.validate_every_n_steps}
                      onChange={value =>
                        setJobConfig(value, 'config.process[0].train.validation_config.validate_every_n_steps')
                      }
                      placeholder="eg. 10"
                      min={1}
                      required
                    />
                    <NumberInput
                      label="Validation Resolution"
                      value={validationConfig.resolution}
                      onChange={value => setJobConfig(value, 'config.process[0].train.validation_config.resolution')}
                      placeholder="eg. 512"
                      min={64}
                      required
                    />
                    <SelectInput
                      label="Validation Sigmas"
                      value={(validationConfig.validation_sigmas ?? [1.0, 0.75, 0.5, 0.25]).join(', ')}
                      onChange={value =>
                        setJobConfig(
                          value.split(',').map((v: string) => parseFloat(v)),
                          'config.process[0].train.validation_config.validation_sigmas',
                        )
                      }
                      options={[
                        { value: '0.5', label: '0.5' },
                        { value: '1, 0.5', label: '1.0, 0.5' },
                        { value: '1, 0.66, 0.33', label: '1.0, 0.66, 0.33' },
                        { value: '1, 0.75, 0.5, 0.25', label: '1.0, 0.75, 0.5, 0.25' },
                      ]}
                    />
                  </div>
                  <div className="mt-4">
                    <label className="block text-xs text-gray-300 mb-2">
                      Validation Images ({validationConfig.validation_items.length})
                    </label>
                    {validationConfig.validation_items.map((item, i) => (
                      <div key={i} className="rounded-lg pl-4 pr-1 py-3 mb-4 bg-gray-950">
                        <div className="flex items-center space-x-4">
                          <SampleControlImage
                            instruction="Add Image"
                            src={item.image_path === '' ? null : item.image_path}
                            onNewImageSelected={imagePath => {
                              setJobConfig(
                                imagePath ?? '',
                                `config.process[0].train.validation_config.validation_items[${i}].image_path`,
                              );
                            }}
                          />
                          <div className="flex-1">
                            <TextInput
                              label="Prompt"
                              value={item.prompt}
                              onChange={value =>
                                setJobConfig(
                                  value,
                                  `config.process[0].train.validation_config.validation_items[${i}].prompt`,
                                )
                              }
                              placeholder="Enter prompt"
                            />
                          </div>
                          <div>
                            <button
                              type="button"
                              onClick={() =>
                                setJobConfig(
                                  validationConfig.validation_items.filter((_, index) => index !== i),
                                  'config.process[0].train.validation_config.validation_items',
                                )
                              }
                              className="rounded-full p-1 text-sm"
                            >
                              <X />
                            </button>
                          </div>
                        </div>
                      </div>
                    ))}
                    <button
                      type="button"
                      onClick={() =>
                        setJobConfig(
                          [...validationConfig.validation_items, { image_path: '', prompt: '' }],
                          'config.process[0].train.validation_config.validation_items',
                        )
                      }
                      className="w-full px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded-lg transition-colors"
                    >
                      Add Validation Image
                    </button>
                  </div>
                </>
              )}
            </Card>
          )}
        </div>
        <div>
          {!isLlmModel && (
            <Card title="Advanced" collapsible>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
                <div>
                  <Checkbox
                    label="Do Differential Guidance"
                    docKey={'train.do_differential_guidance'}
                    className="pt-1"
                    checked={jobConfig.config.process[0].train.do_differential_guidance || false}
                    onChange={value => {
                      let newValue = value == false ? undefined : value;
                      setJobConfig(newValue, 'config.process[0].train.do_differential_guidance');
                      if (!newValue) {
                        setJobConfig(undefined, 'config.process[0].train.differential_guidance_scale');
                      } else if (
                        jobConfig.config.process[0].train.differential_guidance_scale === undefined ||
                        jobConfig.config.process[0].train.differential_guidance_scale === null
                      ) {
                        // set default differential guidance scale to 3.0
                        setJobConfig(3.0, 'config.process[0].train.differential_guidance_scale');
                      }
                    }}
                  />
                  {jobConfig.config.process[0].train.differential_guidance_scale && (
                    <>
                      <NumberInput
                        label="Differential Guidance Scale"
                        className="pt-2"
                        value={(jobConfig.config.process[0].train.differential_guidance_scale as number) || 3.0}
                        onChange={value => setJobConfig(value, 'config.process[0].train.differential_guidance_scale')}
                        placeholder="eg. 3.0"
                        min={0}
                      />
                    </>
                  )}
                </div>
                <div>
                  <Checkbox
                    label="Pool Datasets"
                    docKey={'train.pool_datasets'}
                    className="pt-1"
                    checked={jobConfig.config.process[0].train.pool_datasets || false}
                    disabled={hasRotationEnabled}
                    onChange={value => {
                      if (!hasRotationEnabled) {
                        setJobConfig(value ? true : undefined, 'config.process[0].train.pool_datasets');
                      }
                    }}
                  />
                  {hasRotationEnabled && (
                    <p className="text-xs text-amber-400/90 mt-1">
                      Disabled while Independent Shard Rotation is enabled.
                    </p>
                  )}
                </div>
              </div>
            </Card>
          )}
        </div>
        <div>
          <Card title="Datasets">
            <>
              {jobConfig.config.process[0].datasets.map((dataset, i) => (
                <div key={i} className="p-4 rounded-lg bg-gray-800 relative">
                  <div className="absolute top-2 right-2 flex gap-1">
                    <button
                      type="button"
                      onClick={() => {
                        const duplicated = objectCopy(dataset);
                        delete duplicated.rotation_dataset_id;
                        if (duplicated.rotation_label) {
                          duplicated.rotation_label = `${duplicated.rotation_label} (copy)`;
                        }
                        const datasets = [...jobConfig.config.process[0].datasets];
                        datasets.splice(i + 1, 0, duplicated);
                        setJobConfig(datasets, 'config.process[0].datasets');
                      }}
                      className="bg-gray-700 hover:bg-gray-600 rounded-full p-2 text-sm transition-colors"
                      title="Duplicate Dataset"
                    >
                      <Copy className="w-4 h-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setJobConfig(
                          jobConfig.config.process[0].datasets.filter((_, index) => index !== i),
                          'config.process[0].datasets',
                        )
                      }
                      className="bg-red-600 hover:bg-red-700 text-white rounded-full p-2 text-sm transition-colors"
                      title="Remove Dataset"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  </div>
                  <h2 className="text-lg font-bold mb-4">Dataset {i + 1}</h2>
                  <div className={datasetStyleClass}>
                    <div>
                      <SelectInput
                        label="Target Dataset"
                        value={dataset.folder_path}
                        onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].folder_path`)}
                        options={datasetOptions}
                      />
                      {modelArch?.additionalSections?.includes('datasets.control_path') && (
                        <SelectInput
                          label="Control Dataset"
                          docKey="datasets.control_path"
                          value={dataset.control_path ?? ''}
                          className="pt-2"
                          onChange={value =>
                            setJobConfig(value == '' ? null : value, `config.process[0].datasets[${i}].control_path`)
                          }
                          options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                        />
                      )}
                      {modelArch?.additionalSections?.includes('datasets.multi_control_paths') && (
                        <>
                          <SelectInput
                            label="Control Dataset 1"
                            docKey="datasets.multi_control_paths"
                            value={dataset.control_path_1 ?? ''}
                            className="pt-2"
                            onChange={value =>
                              setJobConfig(
                                value == '' ? null : value,
                                `config.process[0].datasets[${i}].control_path_1`,
                              )
                            }
                            options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                          />
                          <SelectInput
                            label="Control Dataset 2"
                            docKey="datasets.multi_control_paths"
                            value={dataset.control_path_2 ?? ''}
                            className="pt-2"
                            onChange={value =>
                              setJobConfig(
                                value == '' ? null : value,
                                `config.process[0].datasets[${i}].control_path_2`,
                              )
                            }
                            options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                          />
                          <SelectInput
                            label="Control Dataset 3"
                            docKey="datasets.multi_control_paths"
                            value={dataset.control_path_3 ?? ''}
                            className="pt-2"
                            onChange={value =>
                              setJobConfig(
                                value == '' ? null : value,
                                `config.process[0].datasets[${i}].control_path_3`,
                              )
                            }
                            options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                          />
                        </>
                      )}
                      <NumberInput
                        label="LoRA Weight"
                        value={dataset.network_weight}
                        className="pt-2"
                        onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].network_weight`)}
                        placeholder="eg. 1.0"
                      />
                      <NumberInput
                        label="Num Repeats"
                        value={dataset.num_repeats || 1}
                        className="pt-2"
                        onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].num_repeats`)}
                        placeholder="eg. 1"
                        docKey={'dataset.num_repeats'}
                      />
                      <NumberInput
                        label="Batch Size"
                        value={dataset.batch_size ?? null}
                        className="pt-2"
                        onChange={value =>
                          setJobConfig(value == null ? undefined : value, `config.process[0].datasets[${i}].batch_size`)
                        }
                        placeholder={`${jobConfig.config.process[0].train.batch_size}`}
                        min={1}
                        allowEmpty
                      />
                    </div>
                    <div>
                      <TextInput
                        label="Default Caption"
                        value={dataset.default_caption}
                        onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].default_caption`)}
                        placeholder="eg. A photo of a cat"
                      />
                      {!dataset.is_reg && (
                        <>
                          <TextInput
                            label="Trigger Word"
                            docKey="datasets.trigger_word"
                            className="pt-2"
                            value={dataset.trigger_word || ''}
                            onChange={value =>
                              setJobConfig(
                                value.trim() === '' ? undefined : value,
                                `config.process[0].datasets[${i}].trigger_word`,
                              )
                            }
                            placeholder="Optional (inherits job Trigger Word)"
                          />
                          <TextInput
                            label="DOP Class Override"
                            docKey="datasets.diff_output_preservation_class"
                            className="pt-2"
                            value={dataset.diff_output_preservation_class || ''}
                            onChange={value =>
                              setJobConfig(
                                value.trim() === '' ? undefined : value,
                                `config.process[0].datasets[${i}].diff_output_preservation_class`,
                              )
                            }
                            placeholder="Optional (inherits global DOP Class)"
                          />
                          {jobConfig.config.process[0].train.inverse_dop && (
                            <TokenListInput
                              label="Custom Peer Tokens"
                              docKey="datasets.inverse_dop_tokens"
                              className="pt-2"
                              value={dataset.inverse_dop_tokens}
                              onChange={tokens =>
                                setJobConfig(tokens, `config.process[0].datasets[${i}].inverse_dop_tokens`)
                              }
                              placeholder="Auto peers (comma-separated to override)"
                            />
                          )}
                        </>
                      )}
                      <NumberInput
                        label="Caption Dropout Rate"
                        className="pt-2"
                        docKey="datasets.caption_dropout_rate"
                        value={dataset.caption_dropout_rate}
                        onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].caption_dropout_rate`)}
                        placeholder="eg. 0.05"
                        min={0}
                        required
                      />
                      <CreatableSelectInput
                        label="Caption Extension"
                        className="pt-2"
                        value={dataset.caption_ext || 'txt'}
                        onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].caption_ext`)}
                        options={[
                          { value: 'txt', label: 'txt' },
                          { value: 'json', label: 'json' },
                          { value: 'caption', label: 'caption' },
                        ]}
                      />

                      {modelArch?.additionalSections?.includes('datasets.num_frames') && !dataset.auto_frame_count && (
                        <NumberInput
                          label="Num Frames"
                          className="pt-2"
                          docKey="datasets.num_frames"
                          value={dataset.num_frames}
                          onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].num_frames`)}
                          placeholder="eg. 41"
                          min={1}
                          required
                        />
                      )}
                    </div>
                    <div>
                      <FormGroup label="Settings" className="">
                        <Checkbox
                          label="Cache Latents"
                          checked={dataset.cache_latents_to_disk || false}
                          onChange={value =>
                            setJobConfig(value, `config.process[0].datasets[${i}].cache_latents_to_disk`)
                          }
                        />
                        <Checkbox
                          label="Is Regularization"
                          checked={dataset.is_reg || false}
                          onChange={value => {
                            setJobConfig(value, `config.process[0].datasets[${i}].is_reg`);
                            if (value) {
                              setJobConfig(undefined, `config.process[0].datasets[${i}].rotation`);
                              setJobConfig(undefined, `config.process[0].datasets[${i}].rotation_dataset_id`);
                              setJobConfig(undefined, `config.process[0].datasets[${i}].rotation_label`);
                              setJobConfig(undefined, `config.process[0].datasets[${i}].shard_size`);
                              setJobConfig(undefined, `config.process[0].datasets[${i}].num_shards`);
                              setJobConfig(undefined, `config.process[0].datasets[${i}].trigger_word`);
                              setJobConfig(
                                undefined,
                                `config.process[0].datasets[${i}].diff_output_preservation_class`,
                              );
                              setJobConfig(undefined, `config.process[0].datasets[${i}].inverse_dop_tokens`);
                            }
                          }}
                        />
                        {modelArch?.additionalSections?.includes('datasets.auto_frame_count') && (
                          <Checkbox
                            label="Auto Frame Count"
                            checked={dataset.auto_frame_count || false}
                            onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].auto_frame_count`)}
                            docKey="datasets.auto_frame_count"
                          />
                        )}
                        {modelArch?.additionalSections?.includes('datasets.do_i2v') && (
                          <Checkbox
                            label="Do I2V"
                            checked={dataset.do_i2v || false}
                            onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].do_i2v`)}
                            docKey="datasets.do_i2v"
                          />
                        )}
                        {modelArch?.additionalSections?.includes('datasets.do_audio') && (
                          <Checkbox
                            label="Do Audio"
                            checked={dataset.do_audio || false}
                            onChange={value => {
                              if (!value) {
                                setJobConfig(undefined, `config.process[0].datasets[${i}].do_audio`);
                              } else {
                                setJobConfig(value, `config.process[0].datasets[${i}].do_audio`);
                              }
                            }}
                            docKey="datasets.do_audio"
                          />
                        )}
                        {modelArch?.additionalSections?.includes('datasets.audio_normalize') && (
                          <Checkbox
                            label="Audio Normalize"
                            checked={dataset.audio_normalize || false}
                            onChange={value => {
                              if (!value) {
                                setJobConfig(undefined, `config.process[0].datasets[${i}].audio_normalize`);
                              } else {
                                setJobConfig(value, `config.process[0].datasets[${i}].audio_normalize`);
                              }
                            }}
                            docKey="datasets.audio_normalize"
                          />
                        )}
                        {modelArch?.additionalSections?.includes('datasets.audio_preserve_pitch') && (
                          <Checkbox
                            label="Audio Preserve Pitch"
                            checked={dataset.audio_preserve_pitch || false}
                            onChange={value => {
                              if (!value) {
                                setJobConfig(undefined, `config.process[0].datasets[${i}].audio_preserve_pitch`);
                              } else {
                                setJobConfig(value, `config.process[0].datasets[${i}].audio_preserve_pitch`);
                              }
                            }}
                            docKey="datasets.audio_preserve_pitch"
                          />
                        )}
                      </FormGroup>
                      {!isAudioModel && !isLlmModel && (
                        <FormGroup label="Flipping" docKey={'datasets.flip'} className="mt-2">
                          <Checkbox
                            label={
                              <>
                                Flip X <FlipHorizontal2 className="inline-block w-4 h-4 ml-1" />
                              </>
                            }
                            checked={dataset.flip_x || false}
                            onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].flip_x`)}
                          />
                          <Checkbox
                            label={
                              <>
                                Flip Y <FlipVertical2 className="inline-block w-4 h-4 ml-1" />
                              </>
                            }
                            checked={dataset.flip_y || false}
                            onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].flip_y`)}
                          />
                        </FormGroup>
                      )}
                    </div>
                    {!isAudioModel && (
                      <div>
                        <FormGroup label="Resolutions" className="pt-2">
                          <div className="grid grid-cols-2 gap-2">
                            {[
                              [256, 512, 768, 1024],
                              [1280, 1328, 1536, 2048],
                            ].map(resGroup => (
                              <div key={resGroup[0]} className="space-y-2">
                                {resGroup.map(res => (
                                  <Checkbox
                                    key={res}
                                    label={res.toString()}
                                    checked={dataset.resolution.includes(res)}
                                    onChange={value => {
                                      const resolutions = dataset.resolution.includes(res)
                                        ? dataset.resolution.filter(r => r !== res)
                                        : [...dataset.resolution, res];
                                      setJobConfig(resolutions, `config.process[0].datasets[${i}].resolution`);
                                    }}
                                  />
                                ))}
                              </div>
                            ))}
                          </div>
                        </FormGroup>
                      </div>
                    )}
                  </div>
                  {!dataset.is_reg && !isLlmModel && (
                    <div className="mt-4 pt-3 border-t border-gray-700">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <Checkbox
                          label="Independent Shard Rotation"
                          docKey="datasets.rotation"
                          checked={Boolean(dataset.rotation?.enabled)}
                          onChange={value => {
                            if (value) {
                              setJobConfig(
                                objectCopy(defaultDatasetRotationConfig),
                                `config.process[0].datasets[${i}].rotation`,
                              );
                              if (jobConfig.config.process[0].train.pool_datasets) {
                                setJobConfig(undefined, 'config.process[0].train.pool_datasets');
                              }
                            } else {
                              setJobConfig(undefined, `config.process[0].datasets[${i}].rotation`);
                              setJobConfig(undefined, `config.process[0].datasets[${i}].shard_size`);
                              setJobConfig(undefined, `config.process[0].datasets[${i}].num_shards`);
                            }
                          }}
                        />
                        {dataset.rotation?.enabled && (
                          <span className="text-xs text-gray-400">
                            Mode: <span className="text-gray-200">{dataset.rotation.trigger_mode || 'manual'}</span>
                          </span>
                        )}
                      </div>
                      {dataset.rotation?.enabled &&
                        (() => {
                          const rot = dataset.rotation;
                          const triggerMode = rot.trigger_mode || 'manual';
                          const partitionBy =
                            rot.num_shards != null && rot.shard_size == null ? 'num_shards' : 'shard_size';
                          return (
                            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mt-3 pt-3 border-t border-gray-700/70">
                              <div>
                                <FormGroup label="Sharding & Identity">
                                  <TextInput
                                    label="Rotation Label"
                                    value={dataset.rotation_label || ''}
                                    onChange={value =>
                                      setJobConfig(
                                        value.trim() === '' ? undefined : value,
                                        `config.process[0].datasets[${i}].rotation_label`,
                                      )
                                    }
                                    placeholder="Defaults to folder name"
                                  />
                                  <SelectInput
                                    label="Partition By"
                                    className="pt-2"
                                    value={partitionBy}
                                    onChange={value => {
                                      if (value === 'num_shards') {
                                        setJobConfig(
                                          rot.num_shards ?? 4,
                                          `config.process[0].datasets[${i}].rotation.num_shards`,
                                        );
                                        setJobConfig(null, `config.process[0].datasets[${i}].rotation.shard_size`);
                                        setJobConfig(undefined, `config.process[0].datasets[${i}].shard_size`);
                                      } else {
                                        setJobConfig(
                                          rot.shard_size ?? 24,
                                          `config.process[0].datasets[${i}].rotation.shard_size`,
                                        );
                                        setJobConfig(null, `config.process[0].datasets[${i}].rotation.num_shards`);
                                        setJobConfig(undefined, `config.process[0].datasets[${i}].num_shards`);
                                      }
                                    }}
                                    options={[
                                      { value: 'shard_size', label: 'Images per Shard' },
                                      { value: 'num_shards', label: 'Fixed Shard Count' },
                                    ]}
                                  />
                                  {partitionBy === 'num_shards' ? (
                                    <NumberInput
                                      label="Num Shards"
                                      className="pt-2"
                                      value={rot.num_shards ?? 4}
                                      onChange={value => {
                                        if (value != null) {
                                          setJobConfig(value, `config.process[0].datasets[${i}].rotation.num_shards`);
                                          setJobConfig(null, `config.process[0].datasets[${i}].rotation.shard_size`);
                                        }
                                      }}
                                      min={1}
                                      required
                                    />
                                  ) : (
                                    <NumberInput
                                      label="Shard Size"
                                      className="pt-2"
                                      value={rot.shard_size ?? 24}
                                      onChange={value => {
                                        if (value != null) {
                                          setJobConfig(value, `config.process[0].datasets[${i}].rotation.shard_size`);
                                          setJobConfig(null, `config.process[0].datasets[${i}].rotation.num_shards`);
                                        }
                                      }}
                                      min={1}
                                      required
                                    />
                                  )}
                                  <SelectInput
                                    label="Shard Strategy"
                                    className="pt-2"
                                    value={rot.shard_strategy || 'bucket_stratified'}
                                    onChange={value =>
                                      setJobConfig(value, `config.process[0].datasets[${i}].rotation.shard_strategy`)
                                    }
                                    options={[
                                      { value: 'bucket_stratified', label: 'Bucket Stratified' },
                                      { value: 'random', label: 'Random' },
                                      { value: 'sequential', label: 'Sequential' },
                                    ]}
                                  />
                                  <SelectInput
                                    label="Rotation Order"
                                    className="pt-2"
                                    value={rot.rotation_order || 'round_robin'}
                                    onChange={value =>
                                      setJobConfig(value, `config.process[0].datasets[${i}].rotation.rotation_order`)
                                    }
                                    options={[
                                      { value: 'round_robin', label: 'Round Robin' },
                                      { value: 'random_no_repeat', label: 'Random (No Repeat)' },
                                      { value: 'highest_last_loss', label: 'Highest Last Loss' },
                                    ]}
                                  />
                                </FormGroup>
                              </div>

                              <div>
                                <FormGroup label="Trigger Policy">
                                  <SelectInput
                                    label="Trigger Mode"
                                    docKey="datasets.rotation.trigger_mode"
                                    value={triggerMode}
                                    onChange={value => {
                                      setJobConfig(value, `config.process[0].datasets[${i}].rotation.trigger_mode`);
                                      if (value === 'absolute_threshold' && rot.loss_threshold == null) {
                                        setJobConfig(0.5, `config.process[0].datasets[${i}].rotation.loss_threshold`);
                                      }
                                    }}
                                    options={[
                                      { value: 'manual', label: 'Manual Only' },
                                      { value: 'fixed_interval', label: 'Fixed Interval' },
                                      { value: 'plateau', label: 'Plateau (Rolling Windows)' },
                                      { value: 'slope', label: 'Slope (Flattening)' },
                                      { value: 'relative_drop', label: 'Relative Drop' },
                                      { value: 'absolute_threshold', label: 'Absolute Threshold' },
                                    ]}
                                  />
                                  {triggerMode === 'fixed_interval' && (
                                    <NumberInput
                                      label="Interval Steps"
                                      className="pt-2"
                                      value={rot.interval_steps ?? 50}
                                      onChange={value => {
                                        if (value != null) {
                                          setJobConfig(
                                            value,
                                            `config.process[0].datasets[${i}].rotation.interval_steps`,
                                          );
                                        }
                                      }}
                                      min={1}
                                      required
                                    />
                                  )}
                                  {triggerMode === 'plateau' && (
                                    <>
                                      <NumberInput
                                        label="Min Improvement"
                                        className="pt-2"
                                        value={rot.min_improvement ?? 0.01}
                                        onChange={value => {
                                          if (value != null) {
                                            setJobConfig(
                                              value,
                                              `config.process[0].datasets[${i}].rotation.min_improvement`,
                                            );
                                          }
                                        }}
                                        min={0}
                                      />
                                      <NumberInput
                                        label="Compare Window"
                                        className="pt-2"
                                        value={rot.compare_window_size ?? 20}
                                        onChange={value => {
                                          if (value != null) {
                                            setJobConfig(
                                              value,
                                              `config.process[0].datasets[${i}].rotation.compare_window_size`,
                                            );
                                          }
                                        }}
                                        min={1}
                                      />
                                    </>
                                  )}
                                  {triggerMode === 'slope' && (
                                    <NumberInput
                                      label="Min Slope"
                                      className="pt-2"
                                      value={rot.min_slope ?? 0.0001}
                                      onChange={value => {
                                        if (value != null) {
                                          setJobConfig(value, `config.process[0].datasets[${i}].rotation.min_slope`);
                                        }
                                      }}
                                      min={0}
                                    />
                                  )}
                                  {triggerMode === 'relative_drop' && (
                                    <>
                                      <NumberInput
                                        label="Decline Threshold"
                                        className="pt-2"
                                        value={rot.decline_threshold ?? 0.15}
                                        onChange={value => {
                                          if (value != null) {
                                            setJobConfig(
                                              value,
                                              `config.process[0].datasets[${i}].rotation.decline_threshold`,
                                            );
                                          }
                                        }}
                                        min={0}
                                        max={1}
                                      />
                                      <NumberInput
                                        label="Warmup Steps"
                                        className="pt-2"
                                        value={rot.warmup_steps ?? 25}
                                        onChange={value => {
                                          if (value != null) {
                                            setJobConfig(
                                              value,
                                              `config.process[0].datasets[${i}].rotation.warmup_steps`,
                                            );
                                          }
                                        }}
                                        min={1}
                                      />
                                    </>
                                  )}
                                  {triggerMode === 'absolute_threshold' && (
                                    <NumberInput
                                      label="Loss Threshold"
                                      className="pt-2"
                                      value={rot.loss_threshold ?? 0.5}
                                      onChange={value => {
                                        if (value != null) {
                                          setJobConfig(
                                            value,
                                            `config.process[0].datasets[${i}].rotation.loss_threshold`,
                                          );
                                        }
                                      }}
                                      min={0}
                                      required
                                    />
                                  )}
                                  {triggerMode !== 'manual' && (
                                    <>
                                      <NumberInput
                                        label="Min Steps / Shard"
                                        className="pt-2"
                                        value={rot.min_steps_per_shard ?? 30}
                                        onChange={value => {
                                          if (value != null) {
                                            setJobConfig(
                                              value,
                                              `config.process[0].datasets[${i}].rotation.min_steps_per_shard`,
                                            );
                                          }
                                        }}
                                        min={0}
                                      />
                                      <NumberInput
                                        label="Max Steps / Shard"
                                        className="pt-2"
                                        value={rot.max_steps_per_shard ?? null}
                                        onChange={value =>
                                          setJobConfig(
                                            value,
                                            `config.process[0].datasets[${i}].rotation.max_steps_per_shard`,
                                          )
                                        }
                                        placeholder="No cap"
                                        min={Math.max(1, rot.min_steps_per_shard ?? 30)}
                                        allowEmpty
                                      />
                                      {triggerMode !== 'fixed_interval' && (
                                        <NumberInput
                                          label="Patience"
                                          className="pt-2"
                                          value={rot.patience ?? 2}
                                          onChange={value => {
                                            if (value != null) {
                                              setJobConfig(value, `config.process[0].datasets[${i}].rotation.patience`);
                                            }
                                          }}
                                          min={1}
                                        />
                                      )}
                                    </>
                                  )}
                                </FormGroup>
                              </div>

                              <div>
                                <FormGroup label="Loss Accounting & Sampling">
                                  <NumberInput
                                    label="Sampling Weight"
                                    value={rot.sampling_weight ?? 1.0}
                                    onChange={value => {
                                      if (value != null) {
                                        setJobConfig(
                                          value,
                                          `config.process[0].datasets[${i}].rotation.sampling_weight`,
                                        );
                                      }
                                    }}
                                    min={0.01}
                                  />
                                  <NumberInput
                                    label="Shard Seed"
                                    className="pt-2"
                                    value={rot.shard_seed ?? 42}
                                    onChange={value => {
                                      if (value != null) {
                                        setJobConfig(value, `config.process[0].datasets[${i}].rotation.shard_seed`);
                                      }
                                    }}
                                    min={0}
                                  />
                                  <Checkbox
                                    label="Drop Stale Prefetched Samples"
                                    className="pt-2"
                                    checked={rot.strict_stale_drop ?? true}
                                    onChange={value =>
                                      setJobConfig(value, `config.process[0].datasets[${i}].rotation.strict_stale_drop`)
                                    }
                                  />
                                  {triggerMode !== 'manual' && triggerMode !== 'fixed_interval' && (
                                    <>
                                      <Checkbox
                                        label="Timestep-Normalized Loss"
                                        className="pt-2"
                                        checked={rot.timestep_normalize ?? true}
                                        onChange={value =>
                                          setJobConfig(
                                            value,
                                            `config.process[0].datasets[${i}].rotation.timestep_normalize`,
                                          )
                                        }
                                      />
                                      <SelectInput
                                        label="Loss Averaging"
                                        className="pt-2"
                                        value={rot.loss_averaging || 'ema'}
                                        onChange={value =>
                                          setJobConfig(
                                            value,
                                            `config.process[0].datasets[${i}].rotation.loss_averaging`,
                                          )
                                        }
                                        options={[
                                          { value: 'ema', label: 'EMA' },
                                          { value: 'sma', label: 'SMA' },
                                        ]}
                                      />
                                      <NumberInput
                                        label="Window Size"
                                        className="pt-2"
                                        value={rot.window_size ?? 20}
                                        onChange={value => {
                                          if (value != null) {
                                            setJobConfig(
                                              value,
                                              `config.process[0].datasets[${i}].rotation.window_size`,
                                            );
                                          }
                                        }}
                                        min={1}
                                      />
                                      <NumberInput
                                        label="Max Loss CV"
                                        className="pt-2"
                                        value={rot.max_loss_cv ?? null}
                                        onChange={value =>
                                          setJobConfig(value, `config.process[0].datasets[${i}].rotation.max_loss_cv`)
                                        }
                                        placeholder="Disabled"
                                        min={0.01}
                                        allowEmpty
                                      />
                                      <NumberInput
                                        label="Confidence Z"
                                        className="pt-2"
                                        value={rot.confidence_z ?? null}
                                        onChange={value =>
                                          setJobConfig(
                                            value,
                                            `config.process[0].datasets[${i}].rotation.confidence_z`,
                                          )
                                        }
                                        placeholder="Disabled"
                                        min={0}
                                        allowEmpty
                                      />
                                    </>
                                  )}
                                </FormGroup>
                              </div>

                              <div>
                                <FormGroup label="Dynamic Rebalancing">
                                  <Checkbox
                                    label="Dynamic Loss Rebalancing"
                                    docKey="datasets.rotation.dynamic_weight"
                                    checked={Boolean(rot.dynamic_weight)}
                                    onChange={value =>
                                      setJobConfig(value, `config.process[0].datasets[${i}].rotation.dynamic_weight`)
                                    }
                                  />
                                  {rot.dynamic_weight && (
                                    <>
                                      <NumberInput
                                        label="Rebalance Every (Steps)"
                                        className="pt-2"
                                        value={rot.weight_rebalance_every ?? 20}
                                        onChange={value => {
                                          if (value != null) {
                                            setJobConfig(
                                              value,
                                              `config.process[0].datasets[${i}].rotation.weight_rebalance_every`,
                                            );
                                          }
                                        }}
                                        min={1}
                                      />
                                      <NumberInput
                                        label="Min Sampling Weight"
                                        className="pt-2"
                                        value={rot.min_sampling_weight ?? 0.5}
                                        onChange={value => {
                                          if (value != null) {
                                            setJobConfig(
                                              value,
                                              `config.process[0].datasets[${i}].rotation.min_sampling_weight`,
                                            );
                                          }
                                        }}
                                        min={0.05}
                                      />
                                      <NumberInput
                                        label="Max Sampling Weight"
                                        className="pt-2"
                                        value={rot.max_sampling_weight ?? 2.0}
                                        onChange={value => {
                                          if (value != null) {
                                            setJobConfig(
                                              value,
                                              `config.process[0].datasets[${i}].rotation.max_sampling_weight`,
                                            );
                                          }
                                        }}
                                        min={Math.max(0.05, rot.min_sampling_weight ?? 0.5)}
                                      />
                                      <NumberInput
                                        label="Weight Temperature"
                                        className="pt-2"
                                        value={rot.weight_temperature ?? 1.0}
                                        onChange={value => {
                                          if (value != null) {
                                            setJobConfig(
                                              value,
                                              `config.process[0].datasets[${i}].rotation.weight_temperature`,
                                            );
                                          }
                                        }}
                                        min={0.05}
                                      />
                                      <NumberInput
                                        label="Weight EMA Alpha"
                                        className="pt-2"
                                        value={rot.weight_ema_alpha ?? 0.2}
                                        onChange={value => {
                                          if (value != null) {
                                            setJobConfig(
                                              value,
                                              `config.process[0].datasets[${i}].rotation.weight_ema_alpha`,
                                            );
                                          }
                                        }}
                                        min={0.01}
                                        max={1}
                                      />
                                    </>
                                  )}
                                </FormGroup>
                              </div>
                            </div>
                          );
                        })()}
                    </div>
                  )}
                </div>
              ))}
              <button
                type="button"
                onClick={() => {
                  const newDataset = objectCopy(defaultDatasetConfig);
                  // automaticallt add the controls for a new dataset
                  const controls = modelArch?.controls ?? [];
                  newDataset.controls = controls;
                  // arch dataset defaults (datasets[x].*) apply to added datasets too, not just at arch switch
                  for (const key in modelArch?.defaults ?? {}) {
                    const marker = 'datasets[x].';
                    const idx = key.indexOf(marker);
                    if (idx !== -1) {
                      (newDataset as any)[key.slice(idx + marker.length)] = modelArch!.defaults![key][0];
                    }
                  }
                  setJobConfig([...jobConfig.config.process[0].datasets, newDataset], 'config.process[0].datasets');
                }}
                className="w-full px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded-lg transition-colors"
              >
                Add Dataset
              </button>
            </>
          </Card>
        </div>
        <div>
          <Card title="Sample">
            <div className={sampleTopStyleClass}>
              <div>
                <NumberInput
                  label="Sample Every"
                  value={jobConfig.config.process[0].sample.sample_every}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.sample_every')}
                  placeholder="eg. 250"
                  min={1}
                  required
                />
                <NumberInput
                  label="Sample Start Step"
                  value={jobConfig.config.process[0].sample.sample_start_step ?? 0}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.sample_start_step')}
                  placeholder="eg. 0"
                  className="pt-2"
                  min={0}
                  required
                />
                {!isLlmModel && (
                  <>
                    <SelectInput
                      label="Sampler"
                      className="pt-2"
                      value={jobConfig.config.process[0].sample.sampler}
                      onChange={value => setJobConfig(value, 'config.process[0].sample.sampler')}
                      options={[
                        { value: 'flowmatch', label: 'FlowMatch' },
                        { value: 'ddpm', label: 'DDPM' },
                      ]}
                    />
                    <NumberInput
                      label="Guidance Scale"
                      value={jobConfig.config.process[0].sample.guidance_scale}
                      onChange={value => setJobConfig(value, 'config.process[0].sample.guidance_scale')}
                      placeholder="eg. 1.0"
                      className="pt-2"
                      min={0}
                      required
                    />
                    <NumberInput
                      label="Sample Steps"
                      value={jobConfig.config.process[0].sample.sample_steps}
                      onChange={value => setJobConfig(value, 'config.process[0].sample.sample_steps')}
                      placeholder="eg. 1"
                      className="pt-2"
                      min={1}
                      required
                    />
                  </>
                )}
              </div>

              {!isAudioModel && !isLlmModel && (
                <div>
                  <NumberInput
                    label="Width"
                    value={jobConfig.config.process[0].sample.width}
                    onChange={value => setJobConfig(value, 'config.process[0].sample.width')}
                    placeholder="eg. 1024"
                    min={0}
                    required
                  />
                  <NumberInput
                    label="Height"
                    value={jobConfig.config.process[0].sample.height}
                    onChange={value => setJobConfig(value, 'config.process[0].sample.height')}
                    placeholder="eg. 1024"
                    className="pt-2"
                    min={0}
                    required
                  />
                  {isVideoModel && (
                    <div>
                      <NumberInput
                        label="Num Frames"
                        value={jobConfig.config.process[0].sample.num_frames}
                        onChange={value => setJobConfig(value, 'config.process[0].sample.num_frames')}
                        placeholder="eg. 0"
                        className="pt-2"
                        min={0}
                        required
                      />
                      <NumberInput
                        label="FPS"
                        value={jobConfig.config.process[0].sample.fps}
                        onChange={value => setJobConfig(value, 'config.process[0].sample.fps')}
                        placeholder="eg. 0"
                        className="pt-2"
                        min={0}
                        required
                      />
                    </div>
                  )}
                </div>
              )}

              {!isLlmModel && (
                <div>
                  <NumberInput
                    label="Seed"
                    value={jobConfig.config.process[0].sample.seed}
                    onChange={value => setJobConfig(value, 'config.process[0].sample.seed')}
                    placeholder="eg. 0"
                    min={0}
                    required
                  />
                  {modelArch?.additionalSections?.includes('sample.duration') && (
                    <NumberInput
                      label="Duration (seconds)"
                      value={jobConfig.config.process[0].sample.duration ?? 120}
                      onChange={value => setJobConfig(value, 'config.process[0].sample.duration')}
                      placeholder="eg. 120"
                      className="pt-2"
                      min={1}
                      required
                    />
                  )}
                  <Checkbox
                    label="Walk Seed"
                    className="pt-4 pl-2"
                    checked={jobConfig.config.process[0].sample.walk_seed}
                    onChange={value => setJobConfig(value, 'config.process[0].sample.walk_seed')}
                  />
                </div>
              )}
              <div>
                <FormGroup label="Advanced Sampling" className="pt-2">
                  <div>
                    <Checkbox
                      label="Skip First Sample"
                      className="pt-4"
                      checked={jobConfig.config.process[0].train.skip_first_sample || false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.skip_first_sample');
                        // cannot do both, so disable the other
                        if (value) {
                          setJobConfig(false, 'config.process[0].train.force_first_sample');
                        }
                      }}
                    />
                  </div>
                  <div>
                    <Checkbox
                      label="Force First Sample"
                      className="pt-1"
                      checked={jobConfig.config.process[0].train.force_first_sample || false}
                      docKey={'train.force_first_sample'}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.force_first_sample');
                        // cannot do both, so disable the other
                        if (value) {
                          setJobConfig(false, 'config.process[0].train.skip_first_sample');
                        }
                      }}
                    />
                  </div>
                  <div>
                    <Checkbox
                      label="Disable Sampling"
                      className="pt-1"
                      checked={jobConfig.config.process[0].train.disable_sampling || false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.disable_sampling');
                        // cannot do both, so disable the other
                        if (value) {
                          setJobConfig(false, 'config.process[0].train.force_first_sample');
                        }
                      }}
                    />
                  </div>
                </FormGroup>
              </div>
            </div>
            <div className="pt-2 mb-2 flex items-center justify-between">
              <label className="block text-xs text-gray-300">
                Sample Prompts ({jobConfig.config.process[0].sample.samples.length})
              </label>
              {modelArch?.additionalSections?.includes('ideogram_4_prompt') && (
                <button
                  type="button"
                  disabled={jobConfig.config.process[0].sample.samples.length === 0}
                  onClick={() => {
                    const sampleCfg = jobConfig.config.process[0].sample;
                    const items = sampleCfg.samples
                      .map((s, i) => ({
                        index: i,
                        prompt: s.prompt || '',
                        aspectRatio: toAspectRatio(s.width || sampleCfg.width, s.height || sampleCfg.height),
                      }))
                      .filter(it => it.prompt.trim() !== '');
                    if (items.length === 0) return;
                    openUpsamplePromptsModal(items, (index, newPrompt) => {
                      setJobConfig(newPrompt, `config.process[0].sample.samples[${index}].prompt`);
                    });
                  }}
                  className="px-3 py-1.5 text-sm bg-purple-600 hover:bg-purple-700 disabled:opacity-40 disabled:cursor-not-allowed text-white rounded-md inline-flex items-center gap-2"
                >
                  <Wand2 className="w-4 h-4" />
                  Upsample Prompts
                </button>
              )}
            </div>
            {jobConfig.config.process[0].sample.samples.map((sample, i) => (
              <div key={i} className="rounded-lg pl-4 pr-1 mb-4 bg-gray-950">
                <div className="flex items-center space-x-2">
                  <div className="flex-1">
                    <div className="flex">
                      <div className="flex-1">
                        {modelArch?.sampleTags && taggedSampleArr && modelArchTagSections ? (
                          <>
                            {modelArchTagSections.map((sampleTagSection, sti) => (
                              <div key={sti} className="grid w-full lg:grid-flow-col lg:auto-cols-fr gap-4 mt-2">
                                {Object.entries(sampleTagSection).map(([tagKey, tag]) => (
                                  <div key={tagKey} className="mb-2">
                                    {tag.type === 'text' && (
                                      <TextInput
                                        label={tag.title}
                                        value={taggedSampleArr[i][tagKey] ?? ''}
                                        onChange={value => {
                                          let taggedSample = { ...taggedSampleArr[i] };
                                          taggedSample[tagKey] = value;
                                          setJobConfig(
                                            objToTags(taggedSample),
                                            `config.process[0].sample.samples[${i}].prompt`,
                                          );
                                        }}
                                        placeholder={`Enter ${tag.title.toLowerCase()}`}
                                      />
                                    )}
                                    {tag.type === 'multiline' && (
                                      <TextAreaInput
                                        label={tag.title}
                                        value={taggedSampleArr[i][tagKey] ?? ''}
                                        onChange={value => {
                                          let taggedSample = { ...taggedSampleArr[i] };
                                          taggedSample[tagKey] = value;
                                          setJobConfig(
                                            objToTags(taggedSample),
                                            `config.process[0].sample.samples[${i}].prompt`,
                                          );
                                        }}
                                        placeholder={`Enter ${tag.title.toLowerCase()}`}
                                      />
                                    )}
                                    {tag.type === 'number' && (
                                      <NumberInput
                                        label={tag.title}
                                        value={taggedSampleArr[i][tagKey] ?? ''}
                                        onChange={value => {
                                          let taggedSample = { ...taggedSampleArr[i] };
                                          taggedSample[tagKey] = value;
                                          setJobConfig(
                                            objToTags(taggedSample),
                                            `config.process[0].sample.samples[${i}].prompt`,
                                          );
                                        }}
                                        placeholder={`Enter ${tag.title.toLowerCase()}`}
                                      />
                                    )}
                                  </div>
                                ))}
                              </div>
                            ))}
                          </>
                        ) : (
                          <>
                            {modelArch?.hasMultiLinePrompts ? (
                              <TextAreaInput
                                label={`Prompt`}
                                value={sample.prompt}
                                onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].prompt`)}
                                placeholder="Enter prompt"
                                required
                              />
                            ) : (
                              <TextInput
                                label={`Prompt`}
                                value={sample.prompt}
                                onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].prompt`)}
                                placeholder={isLlmModel ? 'blank = LLM Prompt' : 'Enter prompt'}
                                required={!isLlmModel}
                              />
                            )}
                          </>
                        )}

                        {promptBoxFormat && (
                          <div className="mt-2">
                            <button
                              type="button"
                              onClick={() => {
                                const sampleCfg = jobConfig.config.process[0].sample;
                                openPromptBoxEditor({
                                  prompt: sample.prompt || '',
                                  aspectRatio: toAspectRatio(
                                    sample.width || sampleCfg.width,
                                    sample.height || sampleCfg.height,
                                  ),
                                  title: `Prompt #${i + 1}`,
                                  format: promptBoxFormat,
                                  onApply: newPrompt =>
                                    setJobConfig(newPrompt, `config.process[0].sample.samples[${i}].prompt`),
                                });
                              }}
                              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs rounded-md border border-gray-600 text-gray-300 hover:bg-gray-800 transition-colors"
                            >
                              <SquareDashed className="w-3.5 h-3.5" />
                              Edit caption &amp; boxes
                            </button>
                          </div>
                        )}

                        <div className="grid w-full lg:grid-flow-col lg:auto-cols-fr gap-4 mt-2">
                          {!isAudioModel && !isLlmModel && (
                            <TextInput
                              label={`Width`}
                              value={sample.width ? `${sample.width}` : ''}
                              onChange={value => {
                                // remove any non-numeric characters
                                value = value.replace(/\D/g, '');
                                if (value === '') {
                                  // remove the key from the config if empty
                                  let newConfig = objectCopy(jobConfig);
                                  if (newConfig.config.process[0].sample.samples[i]) {
                                    delete newConfig.config.process[0].sample.samples[i].width;
                                    setJobConfig(
                                      newConfig.config.process[0].sample.samples,
                                      'config.process[0].sample.samples',
                                    );
                                  }
                                } else {
                                  const intValue = parseInt(value);
                                  if (!isNaN(intValue)) {
                                    setJobConfig(intValue, `config.process[0].sample.samples[${i}].width`);
                                  } else {
                                    console.warn('Invalid width value:', value);
                                  }
                                }
                              }}
                              placeholder={`${jobConfig.config.process[0].sample.width} (default)`}
                            />
                          )}
                          {!isAudioModel && !isLlmModel && (
                            <TextInput
                              label={`Height`}
                              value={sample.height ? `${sample.height}` : ''}
                              onChange={value => {
                                // remove any non-numeric characters
                                value = value.replace(/\D/g, '');
                                if (value === '') {
                                  // remove the key from the config if empty
                                  let newConfig = objectCopy(jobConfig);
                                  if (newConfig.config.process[0].sample.samples[i]) {
                                    delete newConfig.config.process[0].sample.samples[i].height;
                                    setJobConfig(
                                      newConfig.config.process[0].sample.samples,
                                      'config.process[0].sample.samples',
                                    );
                                  }
                                } else {
                                  const intValue = parseInt(value);
                                  if (!isNaN(intValue)) {
                                    setJobConfig(intValue, `config.process[0].sample.samples[${i}].height`);
                                  } else {
                                    console.warn('Invalid height value:', value);
                                  }
                                }
                              }}
                              placeholder={`${jobConfig.config.process[0].sample.height} (default)`}
                            />
                          )}
                          {!isLlmModel && (
                            <TextInput
                              label={`Seed`}
                              value={sample.seed ? `${sample.seed}` : ''}
                              onChange={value => {
                                // remove any non-numeric characters
                                value = value.replace(/\D/g, '');
                                if (value === '') {
                                  // remove the key from the config if empty
                                  let newConfig = objectCopy(jobConfig);
                                  if (newConfig.config.process[0].sample.samples[i]) {
                                    delete newConfig.config.process[0].sample.samples[i].seed;
                                    setJobConfig(
                                      newConfig.config.process[0].sample.samples,
                                      'config.process[0].sample.samples',
                                    );
                                  }
                                } else {
                                  const intValue = parseInt(value);
                                  if (!isNaN(intValue)) {
                                    setJobConfig(intValue, `config.process[0].sample.samples[${i}].seed`);
                                  } else {
                                    console.warn('Invalid seed value:', value);
                                  }
                                }
                              }}
                              placeholder={`${jobConfig.config.process[0].sample.walk_seed ? jobConfig.config.process[0].sample.seed + i : jobConfig.config.process[0].sample.seed} (default)`}
                            />
                          )}
                          <TextInput
                            label={`LoRA Scale`}
                            value={sample.network_multiplier ? `${sample.network_multiplier}` : ''}
                            onChange={value => {
                              // remove any non-numeric, - or . characters
                              value = value.replace(/[^0-9.-]/g, '');
                              if (value === '') {
                                // remove the key from the config if empty
                                let newConfig = objectCopy(jobConfig);
                                if (newConfig.config.process[0].sample.samples[i]) {
                                  delete newConfig.config.process[0].sample.samples[i].network_multiplier;
                                  setJobConfig(
                                    newConfig.config.process[0].sample.samples,
                                    'config.process[0].sample.samples',
                                  );
                                }
                              } else {
                                // set it as a string
                                setJobConfig(value, `config.process[0].sample.samples[${i}].network_multiplier`);
                                return;
                              }
                            }}
                            placeholder={`1.0 (default)`}
                          />
                        </div>
                      </div>
                      {modelArch?.additionalSections?.includes('datasets.multi_control_paths') && (
                        <FormGroup label="Control Images" className="pt-2 ml-4">
                          <div className="grid grid-cols-1 md:grid-cols-3 gap-2 mt-2 mt-2">
                            {['ctrl_img_1', 'ctrl_img_2', 'ctrl_img_3'].map((ctrlKey, ctrl_idx) => (
                              <SampleControlImage
                                key={ctrlKey}
                                instruction={`Add Control Image ${ctrl_idx + 1}`}
                                className=""
                                src={sample[ctrlKey as keyof typeof sample] as string}
                                onNewImageSelected={imagePath => {
                                  if (!imagePath) {
                                    let newSamples = objectCopy(jobConfig.config.process[0].sample.samples);
                                    delete newSamples[i][ctrlKey as keyof typeof sample];
                                    setJobConfig(newSamples, 'config.process[0].sample.samples');
                                  } else {
                                    setJobConfig(imagePath, `config.process[0].sample.samples[${i}].${ctrlKey}`);
                                  }
                                }}
                              />
                            ))}
                          </div>
                        </FormGroup>
                      )}
                      {modelArch?.additionalSections?.includes('sample.ctrl_img') && (
                        <SampleControlImage
                          className="mt-6 ml-4"
                          instruction={isLlmModel ? 'Add Media' : undefined}
                          allowAudio={isLlmModel}
                          src={sample.ctrl_img}
                          onNewImageSelected={imagePath => {
                            if (!imagePath) {
                              let newSamples = objectCopy(jobConfig.config.process[0].sample.samples);
                              delete newSamples[i].ctrl_img;
                              setJobConfig(newSamples, 'config.process[0].sample.samples');
                            } else {
                              setJobConfig(imagePath, `config.process[0].sample.samples[${i}].ctrl_img`);
                            }
                          }}
                        />
                      )}
                    </div>
                    <div className="pb-4"></div>
                  </div>
                  <div>
                    <button
                      type="button"
                      onClick={() =>
                        setJobConfig(
                          jobConfig.config.process[0].sample.samples.filter((_, index) => index !== i),
                          'config.process[0].sample.samples',
                        )
                      }
                      className="rounded-full p-1 text-sm"
                    >
                      <X />
                    </button>
                  </div>
                </div>
              </div>
            ))}
            <button
              type="button"
              onClick={() =>
                setJobConfig(
                  [...jobConfig.config.process[0].sample.samples, { prompt: '' }],
                  'config.process[0].sample.samples',
                )
              }
              className="w-full px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded-lg transition-colors"
            >
              Add Prompt
            </button>
          </Card>
        </div>

        {status === 'success' && <p className="text-green-500 text-center">Training saved successfully!</p>}
        {status === 'error' && <p className="text-red-500 text-center">Error saving training. Please try again.</p>}
      </form>
      <AddSingleImageModal />
    </>
  );
}
