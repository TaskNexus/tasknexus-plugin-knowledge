import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  Badge,
  Button,
  ConnectionTestBar,
  EmptyState,
  Field,
  Input,
  SaveBar,
  SecretField,
  Select,
  SettingSwitch,
  SettingsQueryGuard,
  SettingsSection,
  confirm,
  errorMessage,
  pluginKeys,
  pluginsApi,
  toast,
  type ConnectionTestStatus,
  type PluginGeneralSettingsSectionProps,
} from '@tasknexus/plugin-sdk'
import { knowledgeApi, knowledgeKeys } from '@/service/knowledge'

const PLUGIN_ID = 'knowledge'
const SECRET_MASK = '***'
const CUSTOM_MODEL_VALUE = '__custom_model__'

interface ProviderFormItem {
  clientKey: string
  id: string
  name: string
  base_url: string
  api_key: string
  has_api_key: boolean
  models_text: string
  batch_size: string
  timeout_seconds: string
  enabled: boolean
}

interface GlobalKnowledgeForm {
  vector_store: {
    backend: 'pg_builtin' | 'pgvector' | 'qdrant'
    qdrant_url: string
    qdrant_api_key: string
    has_qdrant_api_key: boolean
    qdrant_collection_prefix: string
    pgvector_table: string
  }
  embedding_providers: ProviderFormItem[]
  rerank_providers: ProviderFormItem[]
  default_embedding_provider: string
  default_embedding_model: string
  default_rerank_provider: string
  default_rerank_model: string
  web_crawler: {
    block_private_networks: boolean
    allowed_hosts_text: string
    timeout_seconds: string
  }
  max_upload_file_mb: string
}

interface VectorTestState {
  status: ConnectionTestStatus
  detail: string
  latencyMs: number | null
}

function parseModelsList(modelsText: string): string[] {
  return modelsText
    .split(',')
    .map((model) => model.trim())
    .filter(Boolean)
}

function parsePositiveInt(raw: string, fallback: number): number {
  const trimmed = raw.trim()
  if (!trimmed) return fallback
  const parsed = Number(trimmed)
  if (!Number.isFinite(parsed) || parsed <= 0) return fallback
  return Math.floor(parsed)
}

function normalizeForm(raw: unknown, nextKey: () => string): GlobalKnowledgeForm {
  const data = (raw && typeof raw === 'object' ? raw : {}) as Record<string, any>
  const vectorStore = data.vector_store || {}
  const crawler = data.web_crawler || {}
  const rawQdrantKey = String(vectorStore.qdrant_api_key || '')
  const hasQdrantApiKey = Boolean(vectorStore.has_qdrant_api_key || rawQdrantKey === SECRET_MASK)

  return {
    vector_store: {
      backend: vectorStore.backend || 'pg_builtin',
      qdrant_url: vectorStore.qdrant_url || '',
      qdrant_api_key: rawQdrantKey === SECRET_MASK ? '' : rawQdrantKey,
      has_qdrant_api_key: hasQdrantApiKey,
      qdrant_collection_prefix: vectorStore.qdrant_collection_prefix || 'tasknexus_kb',
      pgvector_table: vectorStore.pgvector_table || 'knowledge_pgvector_entries',
    },
    embedding_providers: Array.isArray(data.embedding_providers)
      ? data.embedding_providers.map((item: any) => {
          const rawApiKey = String(item.api_key || '')
          const hasApiKey = Boolean(item.has_api_key || rawApiKey === SECRET_MASK)
          return {
            clientKey: nextKey(),
            id: item.id || '',
            name: item.name || '',
            base_url: item.base_url || '',
            api_key: rawApiKey === SECRET_MASK ? '' : rawApiKey,
            has_api_key: hasApiKey,
            models_text: Array.isArray(item.models) ? item.models.join(', ') : '',
            batch_size: String(item.batch_size ?? 32),
            timeout_seconds: String(item.timeout_seconds ?? 30),
            enabled: item.enabled !== false,
          }
        })
      : [],
    rerank_providers: Array.isArray(data.rerank_providers)
      ? data.rerank_providers.map((item: any) => {
          const rawApiKey = String(item.api_key || '')
          const hasApiKey = Boolean(item.has_api_key || rawApiKey === SECRET_MASK)
          return {
            clientKey: nextKey(),
            id: item.id || '',
            name: item.name || '',
            base_url: item.base_url || '',
            api_key: rawApiKey === SECRET_MASK ? '' : rawApiKey,
            has_api_key: hasApiKey,
            models_text: Array.isArray(item.models) ? item.models.join(', ') : '',
            batch_size: '32',
            timeout_seconds: String(item.timeout_seconds ?? 30),
            enabled: item.enabled !== false,
          }
        })
      : [],
    default_embedding_provider: data.default_embedding_provider || '',
    default_embedding_model: data.default_embedding_model || '',
    default_rerank_provider: data.default_rerank_provider || '',
    default_rerank_model: data.default_rerank_model || '',
    web_crawler: {
      block_private_networks: crawler.block_private_networks !== false,
      allowed_hosts_text: Array.isArray(crawler.allowed_hosts)
        ? crawler.allowed_hosts.join(', ')
        : '',
      timeout_seconds: String(crawler.timeout_seconds ?? 20),
    },
    max_upload_file_mb: String(data.max_upload_file_mb ?? 30),
  }
}

function serializeVectorStore(vectorStore: GlobalKnowledgeForm['vector_store']) {
  return {
    backend: vectorStore.backend,
    qdrant_url: vectorStore.qdrant_url.trim(),
    qdrant_api_key: vectorStore.qdrant_api_key || (vectorStore.has_qdrant_api_key ? SECRET_MASK : ''),
    qdrant_collection_prefix: vectorStore.qdrant_collection_prefix.trim() || 'tasknexus_kb',
    pgvector_table: vectorStore.pgvector_table.trim() || 'knowledge_pgvector_entries',
  }
}

function serializeForm(form: GlobalKnowledgeForm) {
  return {
    vector_store: serializeVectorStore(form.vector_store),
    embedding_providers: form.embedding_providers.map((item) => ({
      id: item.id.trim(),
      name: item.name.trim(),
      base_url: item.base_url.trim(),
      api_key: item.api_key || (item.has_api_key ? SECRET_MASK : ''),
      models: parseModelsList(item.models_text),
      batch_size: parsePositiveInt(item.batch_size, 32),
      timeout_seconds: parsePositiveInt(item.timeout_seconds, 30),
      enabled: item.enabled,
    })),
    rerank_providers: form.rerank_providers.map((item) => ({
      id: item.id.trim(),
      name: item.name.trim(),
      base_url: item.base_url.trim(),
      api_key: item.api_key || (item.has_api_key ? SECRET_MASK : ''),
      models: parseModelsList(item.models_text),
      timeout_seconds: parsePositiveInt(item.timeout_seconds, 30),
      enabled: item.enabled,
    })),
    default_embedding_provider: form.default_embedding_provider.trim(),
    default_embedding_model: form.default_embedding_model.trim(),
    default_rerank_provider: form.default_rerank_provider.trim(),
    default_rerank_model: form.default_rerank_model.trim(),
    web_crawler: {
      block_private_networks: form.web_crawler.block_private_networks,
      allowed_hosts: form.web_crawler.allowed_hosts_text
        .split(',')
        .map((host) => host.trim())
        .filter(Boolean),
      timeout_seconds: parsePositiveInt(form.web_crawler.timeout_seconds, 20),
    },
    max_upload_file_mb: parsePositiveInt(form.max_upload_file_mb, 30),
  }
}

function comparableSnapshot(form: GlobalKnowledgeForm) {
  return {
    ...form,
    embedding_providers: form.embedding_providers.map(({ clientKey: _clientKey, ...rest }) => rest),
    rerank_providers: form.rerank_providers.map(({ clientKey: _clientKey, ...rest }) => rest),
  }
}

function buildProviderSelectOptions(
  providers: ProviderFormItem[],
  currentProviderId: string,
  notSpecifiedLabel: string,
  customLabel: (value: string) => string,
) {
  const options = [{ value: '', label: notSpecifiedLabel }]
  const seen = new Set<string>()
  for (const provider of providers) {
    const providerId = provider.id.trim()
    if (!providerId || seen.has(providerId)) continue
    seen.add(providerId)
    const displayName = provider.name.trim()
    options.push({
      value: providerId,
      label: displayName ? `${displayName} (${providerId})` : providerId,
    })
  }
  const trimmedCurrent = currentProviderId.trim()
  if (trimmedCurrent && !seen.has(trimmedCurrent)) {
    options.push({
      value: trimmedCurrent,
      label: customLabel(trimmedCurrent),
    })
  }
  return options
}

export function GeneralKnowledgeSection({ onDirtyChange }: PluginGeneralSettingsSectionProps) {
  const { t } = useTranslation('knowledge')
  const queryClient = useQueryClient()
  const keySequenceRef = useRef(0)
  const nextClientKey = () => {
    keySequenceRef.current += 1
    return `provider-${keySequenceRef.current}`
  }

  const configQuery = useQuery({
    queryKey: pluginKeys.globalConfig(PLUGIN_ID),
    queryFn: () => pluginsApi.getGlobalConfig(PLUGIN_ID),
  })

  const [form, setForm] = useState<GlobalKnowledgeForm>(() => normalizeForm({}, nextClientKey))
  const [baseline, setBaseline] = useState<GlobalKnowledgeForm>(() =>
    normalizeForm({}, nextClientKey),
  )
  const [initialized, setInitialized] = useState(false)
  const [vectorTestState, setVectorTestState] = useState<VectorTestState>({
    status: 'idle',
    detail: '',
    latencyMs: null,
  })
  const [testingEmbeddingKey, setTestingEmbeddingKey] = useState<string | null>(null)
  const [testingRerankKey, setTestingRerankKey] = useState<string | null>(null)
  const [customEmbeddingModelMode, setCustomEmbeddingModelMode] = useState(false)
  const [customRerankModelMode, setCustomRerankModelMode] = useState(false)

  useEffect(() => {
    if (configQuery.data && !initialized) {
      const loaded = normalizeForm(configQuery.data.config, nextClientKey)
      setForm(loaded)
      setBaseline(loaded)
      setInitialized(true)
    }
  }, [configQuery.data, initialized])

  const dirty = useMemo(() => {
    if (!initialized) return false
    return JSON.stringify(comparableSnapshot(form)) !== JSON.stringify(comparableSnapshot(baseline))
  }, [baseline, form, initialized])

  useEffect(() => {
    onDirtyChange(dirty)
    return () => onDirtyChange(false)
  }, [dirty, onDirtyChange])

  const saveMutation = useMutation({
    mutationFn: () => pluginsApi.updateGlobalConfig(PLUGIN_ID, serializeForm(form)),
    onSuccess: (response) => {
      const saved = normalizeForm(response.config, nextClientKey)
      setForm(saved)
      setBaseline(saved)
      setCustomEmbeddingModelMode(false)
      setCustomRerankModelMode(false)
      queryClient.setQueryData(pluginKeys.globalConfig(PLUGIN_ID), response)
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.options() })
      toast.success(t('settings.saveSuccess'))
    },
    onError: (error) => toast.error(errorMessage(error, t('settings.saveError'))),
  })

  const testVectorMutation = useMutation({
    mutationFn: async () => {
      const startedAt = performance.now()
      const result = await knowledgeApi.testVectorStore(serializeVectorStore(form.vector_store))
      const latencyMs = Math.max(1, Math.round(performance.now() - startedAt))
      return { result, latencyMs }
    },
    onSuccess: ({ result, latencyMs }) => {
      setVectorTestState({
        status: 'success',
        detail: result.detail,
        latencyMs,
      })
      toast.success(result.detail)
    },
    onError: (error) => {
      const message = errorMessage(error)
      setVectorTestState({
        status: 'error',
        detail: message,
        latencyMs: null,
      })
      toast.error(message)
    },
  })

  const updateVectorStore = (patch: Partial<GlobalKnowledgeForm['vector_store']>) => {
    setVectorTestState({ status: 'idle', detail: '', latencyMs: null })
    setForm((current) => ({
      ...current,
      vector_store: { ...current.vector_store, ...patch },
    }))
  }

  const handleReset = () => {
    setForm(baseline)
    setCustomEmbeddingModelMode(false)
    setCustomRerankModelMode(false)
    setVectorTestState({ status: 'idle', detail: '', latencyMs: null })
  }

  const handleAddEmbeddingProvider = () => {
    setForm((current) => ({
      ...current,
      embedding_providers: [
        ...current.embedding_providers,
        {
          clientKey: nextClientKey(),
          id: `embed-${current.embedding_providers.length + 1}`,
          name: t('settings.embedding.defaultNewName'),
          base_url: 'https://api.openai.com/v1',
          api_key: '',
          has_api_key: false,
          models_text: 'text-embedding-3-small',
          batch_size: '32',
          timeout_seconds: '30',
          enabled: true,
        },
      ],
    }))
  }

  const handleAddRerankProvider = () => {
    setForm((current) => ({
      ...current,
      rerank_providers: [
        ...current.rerank_providers,
        {
          clientKey: nextClientKey(),
          id: `rerank-${current.rerank_providers.length + 1}`,
          name: t('settings.rerank.defaultNewName'),
          base_url: 'https://api.siliconflow.cn/v1',
          api_key: '',
          has_api_key: false,
          models_text: 'BAAI/bge-reranker-v2-m3',
          batch_size: '32',
          timeout_seconds: '30',
          enabled: true,
        },
      ],
    }))
  }

  const handleTestEmbedding = async (provider: ProviderFormItem) => {
    setTestingEmbeddingKey(provider.clientKey)
    try {
      const firstModel = parseModelsList(provider.models_text)[0] ?? ''
      const result = await knowledgeApi.testEmbedding({
        provider_id: provider.id.trim(),
        base_url: provider.base_url.trim(),
        api_key: provider.api_key || (provider.has_api_key ? SECRET_MASK : ''),
        model: firstModel,
      })
      toast.success(result.detail)
    } catch (error) {
      toast.error(errorMessage(error))
    } finally {
      setTestingEmbeddingKey(null)
    }
  }

  const handleTestRerank = async (provider: ProviderFormItem) => {
    setTestingRerankKey(provider.clientKey)
    try {
      const firstModel = parseModelsList(provider.models_text)[0] ?? ''
      const result = await knowledgeApi.testRerank({
        provider_id: provider.id.trim(),
        base_url: provider.base_url.trim(),
        api_key: provider.api_key || (provider.has_api_key ? SECRET_MASK : ''),
        model: firstModel,
      })
      toast.success(result.detail)
    } catch (error) {
      toast.error(errorMessage(error))
    } finally {
      setTestingRerankKey(null)
    }
  }

  const handleRemoveEmbeddingProvider = async (provider: ProviderFormItem) => {
    const confirmed = await confirm({
      title: t('settings.providers.removeConfirmTitle', {
        name: provider.name || provider.id,
      }),
      description: t('settings.providers.removeConfirmDescription'),
      confirmText: t('settings.providers.removeAction'),
      destructive: true,
    })
    if (!confirmed) return
    setForm((current) => ({
      ...current,
      embedding_providers: current.embedding_providers.filter(
        (item) => item.clientKey !== provider.clientKey,
      ),
    }))
  }

  const handleRemoveRerankProvider = async (provider: ProviderFormItem) => {
    const confirmed = await confirm({
      title: t('settings.providers.removeConfirmTitle', {
        name: provider.name || provider.id,
      }),
      description: t('settings.providers.removeConfirmDescription'),
      confirmText: t('settings.providers.removeAction'),
      destructive: true,
    })
    if (!confirmed) return
    setForm((current) => ({
      ...current,
      rerank_providers: current.rerank_providers.filter(
        (item) => item.clientKey !== provider.clientKey,
      ),
    }))
  }

  const selectedEmbeddingProvider = useMemo(
    () =>
      form.embedding_providers.find(
        (item) => item.id.trim() === form.default_embedding_provider.trim(),
      ),
    [form.default_embedding_provider, form.embedding_providers],
  )
  const selectedEmbeddingModels = useMemo(
    () => (selectedEmbeddingProvider ? parseModelsList(selectedEmbeddingProvider.models_text) : []),
    [selectedEmbeddingProvider],
  )
  const isCustomEmbeddingModel =
    customEmbeddingModelMode ||
    (Boolean(form.default_embedding_model.trim()) &&
      !selectedEmbeddingModels.includes(form.default_embedding_model.trim()))

  const selectedRerankProvider = useMemo(
    () =>
      form.rerank_providers.find((item) => item.id.trim() === form.default_rerank_provider.trim()),
    [form.default_rerank_provider, form.rerank_providers],
  )
  const selectedRerankModels = useMemo(
    () => (selectedRerankProvider ? parseModelsList(selectedRerankProvider.models_text) : []),
    [selectedRerankProvider],
  )
  const isCustomRerankModel =
    customRerankModelMode ||
    (Boolean(form.default_rerank_model.trim()) &&
      !selectedRerankModels.includes(form.default_rerank_model.trim()))

  const embeddingProviderOptions = useMemo(
    () =>
      buildProviderSelectOptions(
        form.embedding_providers,
        form.default_embedding_provider,
        t('settings.providers.notSpecified'),
        (value) => t('settings.providers.customProviderLabel', { value }),
      ),
    [form.default_embedding_provider, form.embedding_providers, t],
  )

  const rerankProviderOptions = useMemo(
    () =>
      buildProviderSelectOptions(
        form.rerank_providers,
        form.default_rerank_provider,
        t('settings.providers.notSpecified'),
        (value) => t('settings.providers.customProviderLabel', { value }),
      ),
    [form.default_rerank_provider, form.rerank_providers, t],
  )

  const vectorTestTitle =
    vectorTestState.status === 'success'
      ? t('settings.vectorStore.testSuccessTitle')
      : vectorTestState.status === 'error'
        ? t('settings.vectorStore.testErrorTitle')
        : t('settings.vectorStore.testTitle')

  return (
    <SettingsQueryGuard
      isLoading={configQuery.isLoading || (Boolean(configQuery.data) && !initialized)}
      isError={configQuery.isError}
      error={configQuery.error}
      errorTitle={t('settings.loadError')}
      onRetry={() => void configQuery.refetch()}
    >
      <div className="flex flex-col gap-5">
        <SettingsSection
          icon="icon-[ri--database-2-line]"
          iconTone="accent"
          title={t('settings.vectorStore.title')}
          description={t('settings.vectorStore.description')}
        >
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <Field label={t('settings.vectorStore.backend')}>
              <Select
                value={form.vector_store.backend}
                onChange={(value) =>
                  updateVectorStore({
                    backend: value as GlobalKnowledgeForm['vector_store']['backend'],
                  })
                }
                options={[
                  { value: 'pg_builtin', label: t('settings.vectorStore.backendPgBuiltin') },
                  { value: 'pgvector', label: t('settings.vectorStore.backendPgvector') },
                  { value: 'qdrant', label: t('settings.vectorStore.backendQdrant') },
                ]}
              />
            </Field>
            {form.vector_store.backend === 'pgvector' && (
              <Field label={t('settings.vectorStore.pgvectorTable')}>
                <Input
                  value={form.vector_store.pgvector_table}
                  onChange={(event) => updateVectorStore({ pgvector_table: event.target.value })}
                />
              </Field>
            )}
            {form.vector_store.backend === 'qdrant' && (
              <>
                <Field label={t('settings.vectorStore.qdrantUrl')} required>
                  <Input
                    value={form.vector_store.qdrant_url}
                    onChange={(event) => updateVectorStore({ qdrant_url: event.target.value })}
                    placeholder="http://qdrant:6333"
                  />
                </Field>
                <SecretField
                  label={t('settings.vectorStore.qdrantApiKey')}
                  value={form.vector_store.qdrant_api_key}
                  configured={form.vector_store.has_qdrant_api_key}
                  onClear={() =>
                    updateVectorStore({ qdrant_api_key: '', has_qdrant_api_key: false })
                  }
                  onChange={(value) => updateVectorStore({ qdrant_api_key: value })}
                />
                <Field label={t('settings.vectorStore.qdrantCollectionPrefix')}>
                  <Input
                    value={form.vector_store.qdrant_collection_prefix}
                    onChange={(event) =>
                      updateVectorStore({ qdrant_collection_prefix: event.target.value })
                    }
                  />
                </Field>
              </>
            )}
          </div>

          <ConnectionTestBar
            status={vectorTestState.status}
            title={vectorTestTitle}
            description={vectorTestState.detail || t('settings.vectorStore.testIdleDescription')}
            badge={
              vectorTestState.latencyMs !== null ? `${vectorTestState.latencyMs} ms` : undefined
            }
            actionLabel={t('settings.vectorStore.testAction')}
            loading={testVectorMutation.isPending}
            onTest={() => testVectorMutation.mutate()}
          />
        </SettingsSection>

        <div className="grid grid-cols-1 items-start gap-5 2xl:grid-cols-2">
        <SettingsSection
          icon="icon-[ri--sparkling-line]"
          iconTone="accent"
          title={t('settings.embedding.title')}
          description={t('settings.embedding.description')}
          actions={
            <Button size="small" variant="secondary" onClick={handleAddEmbeddingProvider}>
              <span className="icon-[ri--add-line] size-3.5" />
              {t('settings.embedding.addAction')}
            </Button>
          }
        >
          {form.embedding_providers.length === 0 ? (
            <EmptyState
              icon="icon-[ri--sparkling-line]"
              title={t('settings.embedding.emptyTitle')}
              description={t('settings.embedding.emptyDescription')}
              action={
                <Button size="small" variant="secondary" onClick={handleAddEmbeddingProvider}>
                  <span className="icon-[ri--add-line] size-3.5" />
                  {t('settings.embedding.addAction')}
                </Button>
              }
            />
          ) : (
            <div className="flex flex-col gap-4">
              {form.embedding_providers.map((provider) => (
                <div
                  key={provider.clientKey}
                  className="flex flex-col gap-4 rounded-xl border border-divider-regular bg-background-section/50 p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-divider-subtle pb-3">
                    <div className="flex min-w-0 items-center gap-2">
                      <span className="truncate text-text-primary system-sm-semibold">
                        {provider.name || provider.id}
                      </span>
                      <Badge tone={provider.enabled ? 'green' : 'gray'}>
                        {provider.enabled
                          ? t('settings.providers.enabledBadge')
                          : t('settings.providers.disabledBadge')}
                      </Badge>
                    </div>
                    <div className="flex shrink-0 items-center gap-2">
                      <Button
                        size="small"
                        variant="secondary"
                        loading={testingEmbeddingKey === provider.clientKey}
                        onClick={() => void handleTestEmbedding(provider)}
                      >
                        <span className="icon-[ri--pulse-line] size-3.5" />
                        {t('settings.providers.testAction')}
                      </Button>
                      <Button
                        size="small"
                        variant="ghost"
                        tone="destructive"
                        onClick={() => void handleRemoveEmbeddingProvider(provider)}
                      >
                        <span className="icon-[ri--delete-bin-line] size-3.5" />
                        {t('settings.providers.removeAction')}
                      </Button>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                    <Field label={t('settings.providers.id')} required>
                      <Input
                        value={provider.id}
                        onChange={(event) =>
                          setForm((current) => ({
                            ...current,
                            embedding_providers: current.embedding_providers.map((item) =>
                              item.clientKey === provider.clientKey
                                ? { ...item, id: event.target.value }
                                : item,
                            ),
                          }))
                        }
                      />
                    </Field>
                    <Field label={t('settings.providers.name')} required>
                      <Input
                        value={provider.name}
                        onChange={(event) =>
                          setForm((current) => ({
                            ...current,
                            embedding_providers: current.embedding_providers.map((item) =>
                              item.clientKey === provider.clientKey
                                ? { ...item, name: event.target.value }
                                : item,
                            ),
                          }))
                        }
                      />
                    </Field>
                    <SecretField
                      label={t('settings.providers.apiKey')}
                      value={provider.api_key}
                      configured={provider.has_api_key}
                      onClear={() =>
                        setForm((current) => ({
                          ...current,
                          embedding_providers: current.embedding_providers.map((item) =>
                            item.clientKey === provider.clientKey
                              ? { ...item, api_key: '', has_api_key: false }
                              : item,
                          ),
                        }))
                      }
                      onChange={(value) =>
                        setForm((current) => ({
                          ...current,
                          embedding_providers: current.embedding_providers.map((item) =>
                            item.clientKey === provider.clientKey
                              ? { ...item, api_key: value }
                              : item,
                          ),
                        }))
                      }
                    />
                    <Field label={t('settings.providers.baseUrl')} required>
                      <Input
                        value={provider.base_url}
                        onChange={(event) =>
                          setForm((current) => ({
                            ...current,
                            embedding_providers: current.embedding_providers.map((item) =>
                              item.clientKey === provider.clientKey
                                ? { ...item, base_url: event.target.value }
                                : item,
                            ),
                          }))
                        }
                      />
                    </Field>
                    <Field label={t('settings.providers.models')} required>
                      <Input
                        value={provider.models_text}
                        onChange={(event) =>
                          setForm((current) => ({
                            ...current,
                            embedding_providers: current.embedding_providers.map((item) =>
                              item.clientKey === provider.clientKey
                                ? { ...item, models_text: event.target.value }
                                : item,
                            ),
                          }))
                        }
                      />
                    </Field>
                    <div className="grid grid-cols-2 gap-3">
                      <Field label={t('settings.providers.batchSize')}>
                        <Input
                          type="number"
                          min={1}
                          className="tabular-nums"
                          value={provider.batch_size}
                          onChange={(event) =>
                            setForm((current) => ({
                              ...current,
                              embedding_providers: current.embedding_providers.map((item) =>
                                item.clientKey === provider.clientKey
                                  ? { ...item, batch_size: event.target.value }
                                  : item,
                              ),
                            }))
                          }
                        />
                      </Field>
                      <Field label={t('settings.providers.timeoutSeconds')}>
                        <Input
                          type="number"
                          min={5}
                          className="tabular-nums"
                          value={provider.timeout_seconds}
                          onChange={(event) =>
                            setForm((current) => ({
                              ...current,
                              embedding_providers: current.embedding_providers.map((item) =>
                                item.clientKey === provider.clientKey
                                  ? { ...item, timeout_seconds: event.target.value }
                                  : item,
                              ),
                            }))
                          }
                        />
                      </Field>
                    </div>
                  </div>

                  <SettingSwitch
                    compact
                    title={t('settings.providers.enabled')}
                    checked={provider.enabled}
                    onChange={(checked) =>
                      setForm((current) => ({
                        ...current,
                        embedding_providers: current.embedding_providers.map((item) =>
                          item.clientKey === provider.clientKey
                            ? { ...item, enabled: checked }
                            : item,
                        ),
                      }))
                    }
                  />
                </div>
              ))}
            </div>
          )}

          {(form.embedding_providers.length > 0 ||
            form.default_embedding_provider ||
            form.default_embedding_model) && (
            <div className="grid grid-cols-1 gap-4 border-t border-divider-subtle pt-4 md:grid-cols-2">
              <Field label={t('settings.embedding.defaultProvider')}>
                <Select
                  value={form.default_embedding_provider}
                  options={embeddingProviderOptions}
                  onChange={(value) => {
                    const nextProviderId = String(value)
                    const nextProvider = form.embedding_providers.find(
                      (item) => item.id.trim() === nextProviderId,
                    )
                    const nextModels = nextProvider
                      ? parseModelsList(nextProvider.models_text)
                      : []
                    setCustomEmbeddingModelMode(false)
                    setForm((current) => ({
                      ...current,
                      default_embedding_provider: nextProviderId,
                      default_embedding_model: nextModels.includes(
                        current.default_embedding_model.trim(),
                      )
                        ? current.default_embedding_model
                        : (nextModels[0] ?? ''),
                    }))
                  }}
                />
              </Field>
              <Field label={t('settings.embedding.defaultModel')}>
                {selectedEmbeddingModels.length > 0 ? (
                  <div className="flex flex-col gap-2">
                    <Select
                      value={
                        isCustomEmbeddingModel
                          ? CUSTOM_MODEL_VALUE
                          : form.default_embedding_model
                      }
                      options={[
                        { value: '', label: t('settings.providers.notSpecified') },
                        ...selectedEmbeddingModels.map((model) => ({
                          value: model,
                          label: model,
                        })),
                        {
                          value: CUSTOM_MODEL_VALUE,
                          label: t('settings.providers.customModelOption'),
                        },
                      ]}
                      onChange={(value) => {
                        const selected = String(value)
                        if (selected === CUSTOM_MODEL_VALUE) {
                          setCustomEmbeddingModelMode(true)
                          return
                        }
                        setCustomEmbeddingModelMode(false)
                        setForm((current) => ({
                          ...current,
                          default_embedding_model: selected,
                        }))
                      }}
                    />
                    {isCustomEmbeddingModel && (
                      <Input
                        value={form.default_embedding_model}
                        placeholder={t('settings.providers.customModelPlaceholder')}
                        onChange={(event) =>
                          setForm((current) => ({
                            ...current,
                            default_embedding_model: event.target.value,
                          }))
                        }
                      />
                    )}
                  </div>
                ) : (
                  <Input
                    value={form.default_embedding_model}
                    placeholder={t('settings.embedding.defaultModelPlaceholder')}
                    onChange={(event) =>
                      setForm((current) => ({
                        ...current,
                        default_embedding_model: event.target.value,
                      }))
                    }
                  />
                )}
              </Field>
            </div>
          )}
        </SettingsSection>

        <SettingsSection
          icon="icon-[ri--equalizer-line]"
          iconTone="orange"
          title={t('settings.rerank.title')}
          description={t('settings.rerank.description')}
          actions={
            <Button size="small" variant="secondary" onClick={handleAddRerankProvider}>
              <span className="icon-[ri--add-line] size-3.5" />
              {t('settings.rerank.addAction')}
            </Button>
          }
        >
          {form.rerank_providers.length === 0 ? (
            <EmptyState
              icon="icon-[ri--equalizer-line]"
              title={t('settings.rerank.emptyTitle')}
              description={t('settings.rerank.emptyDescription')}
              action={
                <Button size="small" variant="secondary" onClick={handleAddRerankProvider}>
                  <span className="icon-[ri--add-line] size-3.5" />
                  {t('settings.rerank.addAction')}
                </Button>
              }
            />
          ) : (
            <div className="flex flex-col gap-4">
              {form.rerank_providers.map((provider) => (
                <div
                  key={provider.clientKey}
                  className="flex flex-col gap-4 rounded-xl border border-divider-regular bg-background-section/50 p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-divider-subtle pb-3">
                    <div className="flex min-w-0 items-center gap-2">
                      <span className="truncate text-text-primary system-sm-semibold">
                        {provider.name || provider.id}
                      </span>
                      <Badge tone={provider.enabled ? 'green' : 'gray'}>
                        {provider.enabled
                          ? t('settings.providers.enabledBadge')
                          : t('settings.providers.disabledBadge')}
                      </Badge>
                    </div>
                    <div className="flex shrink-0 items-center gap-2">
                      <Button
                        size="small"
                        variant="secondary"
                        loading={testingRerankKey === provider.clientKey}
                        onClick={() => void handleTestRerank(provider)}
                      >
                        <span className="icon-[ri--pulse-line] size-3.5" />
                        {t('settings.providers.testAction')}
                      </Button>
                      <Button
                        size="small"
                        variant="ghost"
                        tone="destructive"
                        onClick={() => void handleRemoveRerankProvider(provider)}
                      >
                        <span className="icon-[ri--delete-bin-line] size-3.5" />
                        {t('settings.providers.removeAction')}
                      </Button>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                    <Field label={t('settings.providers.id')} required>
                      <Input
                        value={provider.id}
                        onChange={(event) =>
                          setForm((current) => ({
                            ...current,
                            rerank_providers: current.rerank_providers.map((item) =>
                              item.clientKey === provider.clientKey
                                ? { ...item, id: event.target.value }
                                : item,
                            ),
                          }))
                        }
                      />
                    </Field>
                    <Field label={t('settings.providers.name')} required>
                      <Input
                        value={provider.name}
                        onChange={(event) =>
                          setForm((current) => ({
                            ...current,
                            rerank_providers: current.rerank_providers.map((item) =>
                              item.clientKey === provider.clientKey
                                ? { ...item, name: event.target.value }
                                : item,
                            ),
                          }))
                        }
                      />
                    </Field>
                    <SecretField
                      label={t('settings.providers.apiKey')}
                      value={provider.api_key}
                      configured={provider.has_api_key}
                      onClear={() =>
                        setForm((current) => ({
                          ...current,
                          rerank_providers: current.rerank_providers.map((item) =>
                            item.clientKey === provider.clientKey
                              ? { ...item, api_key: '', has_api_key: false }
                              : item,
                          ),
                        }))
                      }
                      onChange={(value) =>
                        setForm((current) => ({
                          ...current,
                          rerank_providers: current.rerank_providers.map((item) =>
                            item.clientKey === provider.clientKey
                              ? { ...item, api_key: value }
                              : item,
                          ),
                        }))
                      }
                    />
                    <Field label={t('settings.providers.baseUrl')} required>
                      <Input
                        value={provider.base_url}
                        onChange={(event) =>
                          setForm((current) => ({
                            ...current,
                            rerank_providers: current.rerank_providers.map((item) =>
                              item.clientKey === provider.clientKey
                                ? { ...item, base_url: event.target.value }
                                : item,
                            ),
                          }))
                        }
                      />
                    </Field>
                    <Field label={t('settings.providers.models')} required>
                      <Input
                        value={provider.models_text}
                        onChange={(event) =>
                          setForm((current) => ({
                            ...current,
                            rerank_providers: current.rerank_providers.map((item) =>
                              item.clientKey === provider.clientKey
                                ? { ...item, models_text: event.target.value }
                                : item,
                            ),
                          }))
                        }
                      />
                    </Field>
                    <Field label={t('settings.providers.timeoutSeconds')}>
                      <Input
                        type="number"
                        min={5}
                        className="tabular-nums"
                        value={provider.timeout_seconds}
                        onChange={(event) =>
                          setForm((current) => ({
                            ...current,
                            rerank_providers: current.rerank_providers.map((item) =>
                              item.clientKey === provider.clientKey
                                ? { ...item, timeout_seconds: event.target.value }
                                : item,
                            ),
                          }))
                        }
                      />
                    </Field>
                  </div>

                  <SettingSwitch
                    compact
                    title={t('settings.providers.enabled')}
                    checked={provider.enabled}
                    onChange={(checked) =>
                      setForm((current) => ({
                        ...current,
                        rerank_providers: current.rerank_providers.map((item) =>
                          item.clientKey === provider.clientKey
                            ? { ...item, enabled: checked }
                            : item,
                        ),
                      }))
                    }
                  />
                </div>
              ))}
            </div>
          )}

          {(form.rerank_providers.length > 0 ||
            form.default_rerank_provider ||
            form.default_rerank_model) && (
            <div className="grid grid-cols-1 gap-4 border-t border-divider-subtle pt-4 md:grid-cols-2">
              <Field label={t('settings.rerank.defaultProvider')}>
                <Select
                  value={form.default_rerank_provider}
                  options={rerankProviderOptions}
                  onChange={(value) => {
                    const nextProviderId = String(value)
                    const nextProvider = form.rerank_providers.find(
                      (item) => item.id.trim() === nextProviderId,
                    )
                    const nextModels = nextProvider
                      ? parseModelsList(nextProvider.models_text)
                      : []
                    setCustomRerankModelMode(false)
                    setForm((current) => ({
                      ...current,
                      default_rerank_provider: nextProviderId,
                      default_rerank_model: nextModels.includes(
                        current.default_rerank_model.trim(),
                      )
                        ? current.default_rerank_model
                        : (nextModels[0] ?? ''),
                    }))
                  }}
                />
              </Field>
              <Field label={t('settings.rerank.defaultModel')}>
                {selectedRerankModels.length > 0 ? (
                  <div className="flex flex-col gap-2">
                    <Select
                      value={
                        isCustomRerankModel ? CUSTOM_MODEL_VALUE : form.default_rerank_model
                      }
                      options={[
                        { value: '', label: t('settings.providers.notSpecified') },
                        ...selectedRerankModels.map((model) => ({
                          value: model,
                          label: model,
                        })),
                        {
                          value: CUSTOM_MODEL_VALUE,
                          label: t('settings.providers.customModelOption'),
                        },
                      ]}
                      onChange={(value) => {
                        const selected = String(value)
                        if (selected === CUSTOM_MODEL_VALUE) {
                          setCustomRerankModelMode(true)
                          return
                        }
                        setCustomRerankModelMode(false)
                        setForm((current) => ({
                          ...current,
                          default_rerank_model: selected,
                        }))
                      }}
                    />
                    {isCustomRerankModel && (
                      <Input
                        value={form.default_rerank_model}
                        placeholder={t('settings.providers.customModelPlaceholder')}
                        onChange={(event) =>
                          setForm((current) => ({
                            ...current,
                            default_rerank_model: event.target.value,
                          }))
                        }
                      />
                    )}
                  </div>
                ) : (
                  <Input
                    value={form.default_rerank_model}
                    placeholder={t('settings.rerank.defaultModelPlaceholder')}
                    onChange={(event) =>
                      setForm((current) => ({
                        ...current,
                        default_rerank_model: event.target.value,
                      }))
                    }
                  />
                )}
              </Field>
            </div>
          )}
        </SettingsSection>
        </div>

        <SettingsSection
          icon="icon-[ri--shield-keyhole-line]"
          iconTone="green"
          title={t('settings.security.title')}
          description={t('settings.security.description')}
        >
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <Field label={t('settings.security.maxUploadFileMb')}>
              <Input
                type="number"
                min={1}
                className="tabular-nums"
                value={form.max_upload_file_mb}
                onChange={(event) =>
                  setForm((current) => ({ ...current, max_upload_file_mb: event.target.value }))
                }
              />
            </Field>
            <Field label={t('settings.security.crawlerTimeoutSeconds')}>
              <Input
                type="number"
                min={5}
                className="tabular-nums"
                value={form.web_crawler.timeout_seconds}
                onChange={(event) =>
                  setForm((current) => ({
                    ...current,
                    web_crawler: { ...current.web_crawler, timeout_seconds: event.target.value },
                  }))
                }
              />
            </Field>
          </div>

          <SettingSwitch
            title={t('settings.security.blockPrivateNetworksTitle')}
            description={t('settings.security.blockPrivateNetworksDescription')}
            checked={form.web_crawler.block_private_networks}
            onChange={(checked) =>
              setForm((current) => ({
                ...current,
                web_crawler: { ...current.web_crawler, block_private_networks: checked },
              }))
            }
          />

          <Field label={t('settings.security.allowedHosts')}>
            <Input
              value={form.web_crawler.allowed_hosts_text}
              onChange={(event) =>
                setForm((current) => ({
                  ...current,
                  web_crawler: {
                    ...current.web_crawler,
                    allowed_hosts_text: event.target.value,
                  },
                }))
              }
              placeholder={t('settings.security.allowedHostsPlaceholder')}
            />
          </Field>
        </SettingsSection>

        <SaveBar
          dirty={dirty}
          loading={saveMutation.isPending}
          label={t('settings.save')}
          resetLabel={t('settings.reset')}
          onSave={() => saveMutation.mutate()}
          onReset={handleReset}
        />
      </div>
    </SettingsQueryGuard>
  )
}
