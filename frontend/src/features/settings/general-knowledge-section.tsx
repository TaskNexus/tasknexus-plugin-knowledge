import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import {
  Button,
  Field,
  Input,
  Loading,
  Panel,
  SaveBar,
  Select,
  Switch,
  errorMessage,
  pluginKeys,
  pluginsApi,
  toast,
  type PluginGeneralSettingsSectionProps,
} from '@tasknexus/plugin-sdk'
import { knowledgeApi, knowledgeKeys } from '@/service/knowledge'

interface ProviderFormItem {
  id: string
  name: string
  base_url: string
  api_key: string
  models_text: string
  batch_size?: number
  timeout_seconds: number
  enabled: boolean
}

interface GlobalKnowledgeForm {
  vector_store: {
    backend: 'pg_builtin' | 'pgvector' | 'qdrant'
    qdrant_url: string
    qdrant_api_key: string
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
    timeout_seconds: number
  }
  max_upload_file_mb: number
}

const PLUGIN_ID = 'knowledge'

function normalizeForm(raw: unknown): GlobalKnowledgeForm {
  const data = (raw && typeof raw === 'object' ? raw : {}) as Record<string, any>
  const vectorStore = data.vector_store || {}
  const crawler = data.web_crawler || {}
  return {
    vector_store: {
      backend: vectorStore.backend || 'pg_builtin',
      qdrant_url: vectorStore.qdrant_url || '',
      qdrant_api_key: vectorStore.qdrant_api_key || '',
      qdrant_collection_prefix: vectorStore.qdrant_collection_prefix || 'tasknexus_kb',
      pgvector_table: vectorStore.pgvector_table || 'knowledge_pgvector_entries',
    },
    embedding_providers: Array.isArray(data.embedding_providers)
      ? data.embedding_providers.map((item: any) => ({
          id: item.id || '',
          name: item.name || '',
          base_url: item.base_url || '',
          api_key: item.api_key || '',
          models_text: Array.isArray(item.models) ? item.models.join(', ') : '',
          batch_size: item.batch_size || 32,
          timeout_seconds: item.timeout_seconds || 30,
          enabled: item.enabled !== false,
        }))
      : [],
    rerank_providers: Array.isArray(data.rerank_providers)
      ? data.rerank_providers.map((item: any) => ({
          id: item.id || '',
          name: item.name || '',
          base_url: item.base_url || '',
          api_key: item.api_key || '',
          models_text: Array.isArray(item.models) ? item.models.join(', ') : '',
          timeout_seconds: item.timeout_seconds || 30,
          enabled: item.enabled !== false,
        }))
      : [],
    default_embedding_provider: data.default_embedding_provider || '',
    default_embedding_model: data.default_embedding_model || '',
    default_rerank_provider: data.default_rerank_provider || '',
    default_rerank_model: data.default_rerank_model || '',
    web_crawler: {
      block_private_networks: crawler.block_private_networks !== false,
      allowed_hosts_text: Array.isArray(crawler.allowed_hosts) ? crawler.allowed_hosts.join(', ') : '',
      timeout_seconds: crawler.timeout_seconds || 20,
    },
    max_upload_file_mb: data.max_upload_file_mb || 30,
  }
}

function serializeForm(form: GlobalKnowledgeForm) {
  return {
    vector_store: {
      backend: form.vector_store.backend,
      qdrant_url: form.vector_store.qdrant_url.trim(),
      qdrant_api_key: form.vector_store.qdrant_api_key,
      qdrant_collection_prefix: form.vector_store.qdrant_collection_prefix.trim() || 'tasknexus_kb',
      pgvector_table: form.vector_store.pgvector_table.trim() || 'knowledge_pgvector_entries',
    },
    embedding_providers: form.embedding_providers.map((item) => ({
      id: item.id.trim(),
      name: item.name.trim(),
      base_url: item.base_url.trim(),
      api_key: item.api_key,
      models: item.models_text
        .split(',')
        .map((model) => model.trim())
        .filter(Boolean),
      batch_size: Number(item.batch_size) || 32,
      timeout_seconds: Number(item.timeout_seconds) || 30,
      enabled: item.enabled,
    })),
    rerank_providers: form.rerank_providers.map((item) => ({
      id: item.id.trim(),
      name: item.name.trim(),
      base_url: item.base_url.trim(),
      api_key: item.api_key,
      models: item.models_text
        .split(',')
        .map((model) => model.trim())
        .filter(Boolean),
      timeout_seconds: Number(item.timeout_seconds) || 30,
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
      timeout_seconds: Number(form.web_crawler.timeout_seconds) || 20,
    },
    max_upload_file_mb: Number(form.max_upload_file_mb) || 30,
  }
}

export function GeneralKnowledgeSection({ onDirtyChange }: PluginGeneralSettingsSectionProps) {
  const queryClient = useQueryClient()
  const configQuery = useQuery({
    queryKey: pluginKeys.globalConfig(PLUGIN_ID),
    queryFn: () => pluginsApi.getGlobalConfig(PLUGIN_ID),
  })

  const [form, setForm] = useState<GlobalKnowledgeForm>(() => normalizeForm({}))
  const [baseline, setBaseline] = useState<GlobalKnowledgeForm>(() => normalizeForm({}))
  const [initialized, setInitialized] = useState(false)

  useEffect(() => {
    if (configQuery.data && !initialized) {
      const loaded = normalizeForm(configQuery.data.config)
      setForm(loaded)
      setBaseline(loaded)
      setInitialized(true)
    }
  }, [configQuery.data, initialized])

  const dirty = initialized && JSON.stringify(form) !== JSON.stringify(baseline)
  useEffect(() => {
    onDirtyChange(dirty)
    return () => onDirtyChange(false)
  }, [dirty, onDirtyChange])

  const saveMutation = useMutation({
    mutationFn: () => pluginsApi.updateGlobalConfig(PLUGIN_ID, serializeForm(form)),
    onSuccess: (response) => {
      const saved = normalizeForm(response.config)
      setForm(saved)
      setBaseline(saved)
      queryClient.setQueryData(pluginKeys.globalConfig(PLUGIN_ID), response)
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.options() })
      toast.success('知识库引擎配置已保存')
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const testVectorMutation = useMutation({
    mutationFn: () => knowledgeApi.testVectorStore(form.vector_store),
    onSuccess: (res) => toast.success(res.detail),
    onError: (err) => toast.error(errorMessage(err)),
  })

  if (configQuery.isLoading && !initialized) {
    return <Loading />
  }

  return (
    <div className="space-y-5 pb-16">
      <Panel className="p-5">
        <div className="mb-4 flex items-center justify-between gap-2">
          <div className="text-sm font-semibold">向量存储后端（对齐 Dify BaseVector 抽象）</div>
          <Button size="small" variant="secondary" loading={testVectorMutation.isPending} onClick={() => testVectorMutation.mutate()}>
            检测连接
          </Button>
        </div>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <Field label="存储引擎">
            <Select
              value={form.vector_store.backend}
              onChange={(value) =>
                setForm((prev) => ({
                  ...prev,
                  vector_store: { ...prev.vector_store, backend: value as GlobalKnowledgeForm['vector_store']['backend'] },
                }))
              }
              options={[
                { value: 'pg_builtin', label: 'PostgreSQL 内置存储（零新增容器，推荐默认）' },
                { value: 'pgvector', label: 'PostgreSQL pgvector 扩展（需数据库启用 vector 扩展）' },
                { value: 'qdrant', label: 'Qdrant 外部向量数据库（HTTP REST）' },
              ]}
            />
          </Field>
          {form.vector_store.backend === 'pgvector' && (
            <Field label="pgvector 向量表名">
              <Input
                value={form.vector_store.pgvector_table}
                onChange={(event) =>
                  setForm((prev) => ({
                    ...prev,
                    vector_store: { ...prev.vector_store, pgvector_table: event.target.value },
                  }))
                }
              />
            </Field>
          )}
          {form.vector_store.backend === 'qdrant' && (
            <>
              <Field label="Qdrant 服务地址" required>
                <Input
                  value={form.vector_store.qdrant_url}
                  onChange={(event) =>
                    setForm((prev) => ({
                      ...prev,
                      vector_store: { ...prev.vector_store, qdrant_url: event.target.value },
                    }))
                  }
                  placeholder="http://qdrant:6333"
                />
              </Field>
              <Field label="Qdrant API Key">
                <Input
                  type="password"
                  value={form.vector_store.qdrant_api_key}
                  onChange={(event) =>
                    setForm((prev) => ({
                      ...prev,
                      vector_store: { ...prev.vector_store, qdrant_api_key: event.target.value },
                    }))
                  }
                />
              </Field>
              <Field label="Collection 前缀">
                <Input
                  value={form.vector_store.qdrant_collection_prefix}
                  onChange={(event) =>
                    setForm((prev) => ({
                      ...prev,
                      vector_store: { ...prev.vector_store, qdrant_collection_prefix: event.target.value },
                    }))
                  }
                />
              </Field>
            </>
          )}
        </div>
      </Panel>

      <Panel className="p-5">
        <div className="mb-4 flex items-center justify-between gap-2">
          <div className="text-sm font-semibold">Embedding 模型源（OpenAI 兼容接口）</div>
          <Button
            size="small"
            variant="secondary"
            onClick={() =>
              setForm((prev) => ({
                ...prev,
                embedding_providers: [
                  ...prev.embedding_providers,
                  {
                    id: `embed-${prev.embedding_providers.length + 1}`,
                    name: '新 Embedding 源',
                    base_url: 'https://api.openai.com/v1',
                    api_key: '',
                    models_text: 'text-embedding-3-small',
                    batch_size: 32,
                    timeout_seconds: 30,
                    enabled: true,
                  },
                ],
              }))
            }
          >
            新增 Embedding 源
          </Button>
        </div>
        <div className="space-y-4">
          {form.embedding_providers.map((provider, index) => (
            <div key={index} className="space-y-3 rounded-lg border border-[var(--color-border)] p-4">
              <div className="flex items-center justify-between">
                <div className="text-sm font-medium">{provider.name || provider.id}</div>
                <div className="flex items-center gap-2">
                  <Button
                    size="small"
                    variant="secondary"
                    onClick={async () => {
                      try {
                        const firstModel = provider.models_text.split(',')[0]?.trim() || ''
                        const res = await knowledgeApi.testEmbedding({
                          provider_id: provider.id,
                          base_url: provider.base_url,
                          api_key: provider.api_key,
                          model: firstModel,
                        })
                        toast.success(res.detail)
                      } catch (err) {
                        toast.error(errorMessage(err))
                      }
                    }}
                  >
                    测试连通
                  </Button>
                  <Button
                    size="small"
                    variant="ghost"
                    onClick={() =>
                      setForm((prev) => ({
                        ...prev,
                        embedding_providers: prev.embedding_providers.filter((_, itemIndex) => itemIndex !== index),
                      }))
                    }
                  >
                    移除
                  </Button>
                </div>
              </div>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                <Field label="源 ID" required>
                  <Input
                    value={provider.id}
                    onChange={(event) =>
                      setForm((prev) => ({
                        ...prev,
                        embedding_providers: prev.embedding_providers.map((item, i) =>
                          i === index ? { ...item, id: event.target.value } : item,
                        ),
                      }))
                    }
                  />
                </Field>
                <Field label="显示名称" required>
                  <Input
                    value={provider.name}
                    onChange={(event) =>
                      setForm((prev) => ({
                        ...prev,
                        embedding_providers: prev.embedding_providers.map((item, i) =>
                          i === index ? { ...item, name: event.target.value } : item,
                        ),
                      }))
                    }
                  />
                </Field>
                <Field label="API Key">
                  <Input
                    type="password"
                    value={provider.api_key}
                    onChange={(event) =>
                      setForm((prev) => ({
                        ...prev,
                        embedding_providers: prev.embedding_providers.map((item, i) =>
                          i === index ? { ...item, api_key: event.target.value } : item,
                        ),
                      }))
                    }
                  />
                </Field>
                <Field label="Base URL" required>
                  <Input
                    value={provider.base_url}
                    onChange={(event) =>
                      setForm((prev) => ({
                        ...prev,
                        embedding_providers: prev.embedding_providers.map((item, i) =>
                          i === index ? { ...item, base_url: event.target.value } : item,
                        ),
                      }))
                    }
                  />
                </Field>
                <Field label="模型列表（逗号分隔）" required>
                  <Input
                    value={provider.models_text}
                    onChange={(event) =>
                      setForm((prev) => ({
                        ...prev,
                        embedding_providers: prev.embedding_providers.map((item, i) =>
                          i === index ? { ...item, models_text: event.target.value } : item,
                        ),
                      }))
                    }
                  />
                </Field>
                <Field label="批次大小">
                  <Input
                    type="number"
                    value={String(provider.batch_size || 32)}
                    onChange={(event) =>
                      setForm((prev) => ({
                        ...prev,
                        embedding_providers: prev.embedding_providers.map((item, i) =>
                          i === index ? { ...item, batch_size: Number(event.target.value) } : item,
                        ),
                      }))
                    }
                  />
                </Field>
              </div>
            </div>
          ))}

          {form.embedding_providers.length > 0 && (
            <div className="grid grid-cols-2 gap-3 pt-2">
              <Field label="默认 Embedding 源 ID">
                <Input
                  value={form.default_embedding_provider}
                  onChange={(event) => setForm((prev) => ({ ...prev, default_embedding_provider: event.target.value }))}
                  placeholder="例如：embed-1"
                />
              </Field>
              <Field label="默认 Embedding 模型">
                <Input
                  value={form.default_embedding_model}
                  onChange={(event) => setForm((prev) => ({ ...prev, default_embedding_model: event.target.value }))}
                  placeholder="例如：text-embedding-3-small"
                />
              </Field>
            </div>
          )}
        </div>
      </Panel>

      <Panel className="p-5">
        <div className="mb-4 flex items-center justify-between gap-2">
          <div className="text-sm font-semibold">Rerank 精排模型源（标准 /rerank 接口）</div>
          <Button
            size="small"
            variant="secondary"
            onClick={() =>
              setForm((prev) => ({
                ...prev,
                rerank_providers: [
                  ...prev.rerank_providers,
                  {
                    id: `rerank-${prev.rerank_providers.length + 1}`,
                    name: '新 Rerank 源',
                    base_url: 'https://api.siliconflow.cn/v1',
                    api_key: '',
                    models_text: 'BAAI/bge-reranker-v2-m3',
                    timeout_seconds: 30,
                    enabled: true,
                  },
                ],
              }))
            }
          >
            新增 Rerank 源
          </Button>
        </div>
        <div className="space-y-4">
          {form.rerank_providers.map((provider, index) => (
            <div key={index} className="space-y-3 rounded-lg border border-[var(--color-border)] p-4">
              <div className="flex items-center justify-between">
                <div className="text-sm font-medium">{provider.name || provider.id}</div>
                <div className="flex items-center gap-2">
                  <Button
                    size="small"
                    variant="secondary"
                    onClick={async () => {
                      try {
                        const firstModel = provider.models_text.split(',')[0]?.trim() || ''
                        const res = await knowledgeApi.testRerank({
                          provider_id: provider.id,
                          base_url: provider.base_url,
                          api_key: provider.api_key,
                          model: firstModel,
                        })
                        toast.success(res.detail)
                      } catch (err) {
                        toast.error(errorMessage(err))
                      }
                    }}
                  >
                    测试连通
                  </Button>
                  <Button
                    size="small"
                    variant="ghost"
                    onClick={() =>
                      setForm((prev) => ({
                        ...prev,
                        rerank_providers: prev.rerank_providers.filter((_, itemIndex) => itemIndex !== index),
                      }))
                    }
                  >
                    移除
                  </Button>
                </div>
              </div>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                <Field label="源 ID" required>
                  <Input
                    value={provider.id}
                    onChange={(event) =>
                      setForm((prev) => ({
                        ...prev,
                        rerank_providers: prev.rerank_providers.map((item, i) =>
                          i === index ? { ...item, id: event.target.value } : item,
                        ),
                      }))
                    }
                  />
                </Field>
                <Field label="显示名称" required>
                  <Input
                    value={provider.name}
                    onChange={(event) =>
                      setForm((prev) => ({
                        ...prev,
                        rerank_providers: prev.rerank_providers.map((item, i) =>
                          i === index ? { ...item, name: event.target.value } : item,
                        ),
                      }))
                    }
                  />
                </Field>
                <Field label="API Key">
                  <Input
                    type="password"
                    value={provider.api_key}
                    onChange={(event) =>
                      setForm((prev) => ({
                        ...prev,
                        rerank_providers: prev.rerank_providers.map((item, i) =>
                          i === index ? { ...item, api_key: event.target.value } : item,
                        ),
                      }))
                    }
                  />
                </Field>
                <Field label="Base URL" required>
                  <Input
                    value={provider.base_url}
                    onChange={(event) =>
                      setForm((prev) => ({
                        ...prev,
                        rerank_providers: prev.rerank_providers.map((item, i) =>
                          i === index ? { ...item, base_url: event.target.value } : item,
                        ),
                      }))
                    }
                  />
                </Field>
                <Field label="模型列表（逗号分隔）" required>
                  <Input
                    value={provider.models_text}
                    onChange={(event) =>
                      setForm((prev) => ({
                        ...prev,
                        rerank_providers: prev.rerank_providers.map((item, i) =>
                          i === index ? { ...item, models_text: event.target.value } : item,
                        ),
                      }))
                    }
                  />
                </Field>
              </div>
            </div>
          ))}
        </div>
      </Panel>

      <Panel className="p-5">
        <div className="mb-4 text-sm font-semibold">网页抓取安全与上传限额</div>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <Field label="单文件上传上限（MB）">
            <Input
              type="number"
              value={String(form.max_upload_file_mb)}
              onChange={(event) => setForm((prev) => ({ ...prev, max_upload_file_mb: Number(event.target.value) }))}
            />
          </Field>
          <Field label="网页抓取超时（秒）">
            <Input
              type="number"
              value={String(form.web_crawler.timeout_seconds)}
              onChange={(event) =>
                setForm((prev) => ({
                  ...prev,
                  web_crawler: { ...prev.web_crawler, timeout_seconds: Number(event.target.value) },
                }))
              }
            />
          </Field>
          <Field label="阻止内网 SSRF 地址">
            <div className="flex h-9 items-center gap-2">
              <Switch
                checked={form.web_crawler.block_private_networks}
                onChange={(checked) =>
                  setForm((prev) => ({
                    ...prev,
                    web_crawler: { ...prev.web_crawler, block_private_networks: checked },
                  }))
                }
              />
              <span className="text-xs text-[var(--color-text-secondary)]">默认拦截私网与环回地址</span>
            </div>
          </Field>
        </div>
        <div className="mt-3">
          <Field label="允许抓取的内网白名单域名（逗号分隔）">
            <Input
              value={form.web_crawler.allowed_hosts_text}
              onChange={(event) =>
                setForm((prev) => ({
                  ...prev,
                  web_crawler: { ...prev.web_crawler, allowed_hosts_text: event.target.value },
                }))
              }
              placeholder="例如：wiki.internal.local, docs.gem.io"
            />
          </Field>
        </div>
      </Panel>

      <SaveBar
        dirty={dirty}
        loading={saveMutation.isPending}
        onSave={() => saveMutation.mutate()}
      />
    </div>
  )
}
