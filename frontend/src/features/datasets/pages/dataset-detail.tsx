import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { useNavigate, useParams } from 'react-router'
import {
  Avatar,
  Badge,
  Button,
  Checkbox,
  Dialog,
  EmptyState,
  Field,
  Input,
  Loading,
  PageBody,
  PageHeader,
  Panel,
  SearchInput,
  SegmentedControl,
  Select,
  Switch,
  Textarea,
  confirm,
  errorMessage,
  formatDateTime,
  formatRelative,
  toast,
} from '@tasknexus/plugin-sdk'
import {
  knowledgeApi,
  knowledgeKeys,
  type DatasetPermission,
  type HitTestingRecord,
  type IndexingTechnique,
  type KnowledgeDocument,
  type SearchMethod,
} from '@/service/knowledge'

type DetailTab = 'documents' | 'hit-testing' | 'settings'

const STATUS_BADGE_MAP: Record<string, { label: string; tone: 'green' | 'blue' | 'orange' | 'red' | 'gray' }> = {
  available: { label: '可用', tone: 'green' },
  indexing: { label: '索引中', tone: 'blue' },
  queuing: { label: '排队中', tone: 'blue' },
  paused: { label: '已暂停', tone: 'orange' },
  disabled: { label: '已禁用', tone: 'gray' },
  archived: { label: '已归档', tone: 'gray' },
  error: { label: '错误', tone: 'red' },
}

const SOURCE_LABELS: Record<string, string> = {
  upload_file: '本地文件',
  manual_text: '手动文本',
  feishu_doc: '飞书文档',
  gitlab_repo: 'GitLab',
  web_crawl: '网页抓取',
}

export default function DatasetDetailPage() {
  const { datasetId = '' } = useParams()
  const navigate = useNavigate()
  const queryClient = useQueryClient()

  const [activeTab, setActiveTab] = useState<DetailTab>('documents')
  const [docKeyword, setDocKeyword] = useState('')
  const [docStatus, setDocStatus] = useState('all')
  const [metaModalDoc, setMetaModalDoc] = useState<KnowledgeDocument | null>(null)
  const [metaDraft, setMetaDraft] = useState<Record<string, string>>({})

  const [hitQuery, setHitQuery] = useState('')
  const [hitMethod, setHitMethod] = useState<SearchMethod>('hybrid_search')
  const [hitTopK, setHitTopK] = useState(4)
  const [hitThresholdEnabled, setHitThresholdEnabled] = useState(false)
  const [hitThreshold, setHitThreshold] = useState(0.5)
  const [hitVectorWeight, setHitVectorWeight] = useState(0.7)
  const [hitFilterField, setHitFilterField] = useState('')
  const [hitFilterOp, setHitFilterOp] = useState('is')
  const [hitFilterValue, setHitFilterValue] = useState('')
  const [hitResults, setHitResults] = useState<HitTestingRecord[]>([])

  const [editName, setEditName] = useState('')
  const [editDesc, setEditDesc] = useState('')
  const [editPermission, setEditPermission] = useState<DatasetPermission>('project_members')
  const [editShared, setEditShared] = useState(false)
  const [editEnableApi, setEditEnableApi] = useState(true)
  const [editBuiltInMeta, setEditBuiltInMeta] = useState(false)
  const [editTechnique, setEditTechnique] = useState<IndexingTechnique>('economy')
  const [editEmbedProvider, setEditEmbedProvider] = useState('')
  const [editEmbedModel, setEditEmbedModel] = useState('')
  const [editSearchMethod, setEditSearchMethod] = useState<SearchMethod>('hybrid_search')
  const [editTopK, setEditTopK] = useState(4)
  const [editScoreEnabled, setEditScoreEnabled] = useState(false)
  const [editScoreThreshold, setEditScoreThreshold] = useState(0.5)
  const [selectedMemberIds, setSelectedMemberIds] = useState<number[]>([])
  const [newMetaName, setNewMetaName] = useState('')
  const [newMetaType, setNewMetaType] = useState<'string' | 'number' | 'time'>('string')

  const optionsQuery = useQuery({
    queryKey: knowledgeKeys.options(),
    queryFn: knowledgeApi.getOptions,
  })

  const datasetQuery = useQuery({
    queryKey: knowledgeKeys.dataset(datasetId),
    queryFn: () => knowledgeApi.getDataset(datasetId),
    enabled: Boolean(datasetId),
  })

  const documentsQuery = useQuery({
    queryKey: knowledgeKeys.documents(datasetId, { keyword: docKeyword, status: docStatus }),
    queryFn: () =>
      knowledgeApi.listDocuments(datasetId, {
        keyword: docKeyword.trim() || undefined,
        status: docStatus !== 'all' ? docStatus : undefined,
      }),
    enabled: Boolean(datasetId) && activeTab === 'documents' && datasetQuery.data?.provider !== 'external',
  })

  const metadataQuery = useQuery({
    queryKey: knowledgeKeys.metadata(datasetId),
    queryFn: () => knowledgeApi.listMetadataFields(datasetId),
    enabled: Boolean(datasetId),
  })

  const queryLogsQuery = useQuery({
    queryKey: knowledgeKeys.queries(datasetId),
    queryFn: () => knowledgeApi.listQueryLogs(datasetId),
    enabled: Boolean(datasetId) && activeTab === 'hit-testing',
  })

  const permissionsQuery = useQuery({
    queryKey: knowledgeKeys.permissions(datasetId),
    queryFn: () => knowledgeApi.getPermissions(datasetId),
    enabled: Boolean(datasetId) && activeTab === 'settings',
  })

  useEffect(() => {
    const dataset = datasetQuery.data
    if (!dataset) return
    if (dataset.provider === 'external' && activeTab === 'documents') {
      setActiveTab('hit-testing')
    }
    setEditName(dataset.name)
    setEditDesc(dataset.description)
    setEditPermission(dataset.permission)
    setEditShared(dataset.is_shared)
    setEditEnableApi(dataset.enable_api)
    setEditBuiltInMeta(dataset.built_in_field_enabled)
    setEditTechnique(dataset.indexing_technique)
    setEditEmbedProvider(dataset.embedding_provider)
    setEditEmbedModel(dataset.embedding_model)
    setEditSearchMethod(dataset.retrieval_model.search_method)
    setEditTopK(dataset.retrieval_model.top_k)
    setEditScoreEnabled(dataset.retrieval_model.score_threshold_enabled)
    setEditScoreThreshold(dataset.retrieval_model.score_threshold)
    setHitMethod(dataset.retrieval_model.search_method)
    setHitTopK(dataset.retrieval_model.top_k)
    setHitThresholdEnabled(dataset.retrieval_model.score_threshold_enabled)
    setHitThreshold(dataset.retrieval_model.score_threshold)
    setHitVectorWeight(dataset.retrieval_model.weights?.vector_weight ?? 0.7)
  }, [datasetQuery.data])

  useEffect(() => {
    if (permissionsQuery.data) {
      setSelectedMemberIds(permissionsQuery.data.selected_user_ids)
    }
  }, [permissionsQuery.data])

  const docActionMutation = useMutation({
    mutationFn: ({ documentId, action }: { documentId: string; action: string }) =>
      knowledgeApi.documentAction(datasetId, documentId, action),
    onSuccess: () => {
      toast.success('操作已执行')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.documents(datasetId) })
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.dataset(datasetId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const deleteDocMutation = useMutation({
    mutationFn: (documentId: string) => knowledgeApi.deleteDocument(datasetId, documentId),
    onSuccess: () => {
      toast.success('文档已删除')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.documents(datasetId) })
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.dataset(datasetId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const saveDocMetadataMutation = useMutation({
    mutationFn: () =>
      knowledgeApi.batchUpdateDocumentMetadata(datasetId, [
        { document_id: metaModalDoc!.id, metadata: metaDraft },
      ]),
    onSuccess: () => {
      toast.success('文档元数据已保存')
      setMetaModalDoc(null)
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.documents(datasetId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const hitTestingMutation = useMutation({
    mutationFn: () => {
      const metadataConditions =
        hitFilterField && (hitFilterOp === 'empty' || hitFilterOp === 'not empty' || hitFilterValue.trim())
          ? {
              logical_operator: 'and',
              conditions: [
                {
                  name: hitFilterField,
                  comparison_operator: hitFilterOp,
                  value: hitFilterValue.trim(),
                },
              ],
            }
          : undefined
      return knowledgeApi.hitTesting(datasetId, {
        query: hitQuery.trim(),
        retrieval_model: {
          search_method: datasetQuery.data?.indexing_technique === 'economy' ? 'keyword_search' : hitMethod,
          top_k: hitTopK,
          score_threshold_enabled: hitThresholdEnabled,
          score_threshold: hitThreshold,
          weights: {
            vector_weight: hitVectorWeight,
            keyword_weight: Number((1 - hitVectorWeight).toFixed(2)),
          },
        },
        metadata_filtering_conditions: metadataConditions,
      })
    },
    onSuccess: (res) => {
      setHitResults(res.records)
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.queries(datasetId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const saveSettingsMutation = useMutation({
    mutationFn: async () => {
      const updated = await knowledgeApi.updateDataset(datasetId, {
        name: editName.trim(),
        description: editDesc.trim(),
        permission: editPermission,
        is_shared: editShared,
        enable_api: editEnableApi,
        built_in_field_enabled: editBuiltInMeta,
        indexing_technique: editTechnique,
        embedding_provider: editEmbedProvider,
        embedding_model: editEmbedModel,
        retrieval_model: {
          search_method: editTechnique === 'economy' ? 'keyword_search' : editSearchMethod,
          top_k: editTopK,
          score_threshold_enabled: editScoreEnabled,
          score_threshold: editScoreThreshold,
        },
      })
      if (editPermission === 'partial_members') {
        await knowledgeApi.updatePermissions(datasetId, {
          user_ids: selectedMemberIds,
          permission: editPermission,
          is_shared: editShared,
        })
      }
      return updated
    },
    onSuccess: (updated) => {
      toast.success(updated.reindexing ? '设置已保存，正在后台重新建立索引' : '知识库设置已保存')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.dataset(datasetId) })
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.metadata(datasetId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const addMetadataFieldMutation = useMutation({
    mutationFn: () =>
      knowledgeApi.createMetadataField(datasetId, {
        name: newMetaName.trim(),
        field_type: newMetaType,
      }),
    onSuccess: () => {
      setNewMetaName('')
      toast.success('元数据字段已添加')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.metadata(datasetId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const deleteMetadataFieldMutation = useMutation({
    mutationFn: (fieldId: string) => knowledgeApi.deleteMetadataField(datasetId, fieldId),
    onSuccess: () => {
      toast.success('元数据字段已删除')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.metadata(datasetId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  if (datasetQuery.isLoading || !datasetQuery.data) {
    return <Loading />
  }

  const dataset = datasetQuery.data
  const embeddingProviders = optionsQuery.data?.embedding_providers ?? []
  const allMetaFields = [
    ...(metadataQuery.data?.custom_fields ?? []),
    ...(metadataQuery.data?.built_in_field_enabled ? metadataQuery.data.built_in_fields : []),
  ]

  return (
    <div className="flex h-full flex-col">
      <PageHeader
        title={dataset.name}
        description={dataset.description || `${dataset.project_name} · ${dataset.document_count} 篇文档`}
        actions={
          <div className="flex items-center gap-2">
            <Button variant="secondary" onClick={() => navigate('/knowledge')}>
              返回列表
            </Button>
            {dataset.can_manage && dataset.provider === 'vendor' && (
              <Button variant="primary" onClick={() => navigate(`/knowledge/${dataset.id}/documents/create`)}>
                <span className="icon-[ri--add-line] mr-1.5 text-base" />
                添加文档
              </Button>
            )}
          </div>
        }
      />

      <PageBody>
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="space-y-2 lg:col-span-2">
            {[
              ...(dataset.provider === 'vendor'
                ? [{ key: 'documents' as const, label: '文档', icon: 'icon-[ri--file-list-3-line]' }]
                : []),
              { key: 'hit-testing' as const, label: '召回测试', icon: 'icon-[ri--crosshair-2-line]' },
              { key: 'settings' as const, label: '设置', icon: 'icon-[ri--settings-3-line]' },
            ].map((item) => (
              <button
                key={item.key}
                type="button"
                onClick={() => setActiveTab(item.key)}
                className={`flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                  activeTab === item.key
                    ? 'bg-[var(--color-accent-soft)] text-[var(--color-accent)]'
                    : 'text-[var(--color-text-secondary)] hover:bg-[var(--color-surface-subtle)]'
                }`}
              >
                <span className={`${item.icon} text-base`} />
                <span>{item.label}</span>
              </button>
            ))}

            <div className="mt-4 space-y-1.5 rounded-lg border border-[var(--color-border-subtle)] p-3 text-xs text-[var(--color-text-tertiary)]">
              <div className="font-medium text-[var(--color-text-secondary)]">知识库概览</div>
              <div>模式：{dataset.indexing_technique === 'high_quality' ? '高质量' : '经济模式'}</div>
              <div>跨项目共享：{dataset.is_shared ? '已开启' : '未开启'}</div>
              <div className="break-all text-[11px]">ID: {dataset.id}</div>
            </div>
          </div>

          <div className="lg:col-span-10">
            {activeTab === 'documents' && (
              <Panel className="p-5">
                <div className="mb-3 text-sm font-semibold">文档列表</div>
                <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                  <SegmentedControl
                    value={docStatus}
                    onChange={(value) => setDocStatus(String(value))}
                    options={[
                      { value: 'all', label: '全部' },
                      { value: 'available', label: '可用' },
                      { value: 'indexing', label: '索引中' },
                      { value: 'disabled', label: '已禁用' },
                      { value: 'error', label: '错误' },
                      { value: 'archived', label: '已归档' },
                    ]}
                  />
                  <div className="w-64">
                    <SearchInput
                      value={docKeyword}
                      onChange={setDocKeyword}
                      placeholder="搜索文档名称..."
                    />
                  </div>
                </div>

                {documentsQuery.isLoading ? (
                  <Loading />
                ) : !documentsQuery.data || documentsQuery.data.length === 0 ? (
                  <EmptyState
                    icon="icon-[ri--file-text-line]"
                    title="暂无文档"
                    description="点击右上角「添加文档」导入本地文件、飞书文档、GitLab 仓库或网页。"
                  />
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-sm">
                      <thead className="border-b border-[var(--color-border)] text-xs text-[var(--color-text-tertiary)]">
                        <tr>
                          <th className="py-2.5 pr-3">文档名称</th>
                          <th className="py-2.5 px-3">来源</th>
                          <th className="py-2.5 px-3">分段 / 字数</th>
                          <th className="py-2.5 px-3">召回次数</th>
                          <th className="py-2.5 px-3">状态</th>
                          <th className="py-2.5 px-3">更新时间</th>
                          <th className="py-2.5 pl-3 text-right">操作</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--color-border-subtle)]">
                        {documentsQuery.data.map((doc) => {
                          const statusMeta = STATUS_BADGE_MAP[doc.display_status] || {
                            label: doc.display_status,
                            tone: 'gray' as const,
                          }
                          return (
                            <tr key={doc.id} className="hover:bg-[var(--color-surface-subtle)]">
                              <td className="py-3 pr-3">
                                <button
                                  type="button"
                                  onClick={() => navigate(`/knowledge/${dataset.id}/documents/${doc.id}`)}
                                  className="text-left font-medium text-[var(--color-text-primary)] hover:text-[var(--color-accent)]"
                                >
                                  {doc.name}
                                </button>
                                {doc.error && (
                                  <div className="mt-0.5 max-w-md truncate text-xs text-[var(--color-danger)]">
                                    {doc.error}
                                  </div>
                                )}
                              </td>
                              <td className="py-3 px-3 text-xs text-[var(--color-text-secondary)]">
                                {SOURCE_LABELS[doc.data_source_type] || doc.data_source_type}
                              </td>
                              <td className="py-3 px-3 text-xs text-[var(--color-text-secondary)]">
                                {doc.segment_count} 段 · {doc.word_count.toLocaleString()} 字
                              </td>
                              <td className="py-3 px-3 text-xs text-[var(--color-text-secondary)]">
                                {doc.hit_count}
                              </td>
                              <td className="py-3 px-3">
                                <Badge tone={statusMeta.tone}>{statusMeta.label}</Badge>
                              </td>
                              <td className="py-3 px-3 text-xs text-[var(--color-text-tertiary)]">
                                {formatRelative(doc.updated_at)}
                              </td>
                              <td className="py-3 pl-3 text-right">
                                <div className="flex items-center justify-end gap-1.5">
                                  {dataset.can_manage && (
                                    <>
                                      <Switch
                                        checked={doc.enabled}
                                        onChange={(checked) =>
                                          docActionMutation.mutate({
                                            documentId: doc.id,
                                            action: checked ? 'enable' : 'disable',
                                          })
                                        }
                                      />
                                      {['feishu_doc', 'gitlab_repo', 'web_crawl'].includes(doc.data_source_type) && (
                                        <Button
                                          size="small"
                                          variant="ghost"
                                          onClick={() => docActionMutation.mutate({ documentId: doc.id, action: 'sync' })}
                                        >
                                          同步
                                        </Button>
                                      )}
                                      {doc.indexing_status === 'error' && (
                                        <Button
                                          size="small"
                                          variant="ghost"
                                          onClick={() => docActionMutation.mutate({ documentId: doc.id, action: 'retry' })}
                                        >
                                          重试
                                        </Button>
                                      )}
                                      <Button
                                        size="small"
                                        variant="ghost"
                                        onClick={() => {
                                          setMetaModalDoc(doc)
                                          const draft: Record<string, string> = {}
                                          Object.entries(doc.doc_metadata || {}).forEach(([k, v]) => {
                                            draft[k] = String(v ?? '')
                                          })
                                          setMetaDraft(draft)
                                        }}
                                      >
                                        元数据
                                      </Button>
                                      <Button
                                        size="small"
                                        variant="ghost"
                                        onClick={async () => {
                                          const ok = await confirm({
                                            title: `删除文档「${doc.name}」`,
                                            description: '将同时删除该文档的分段与向量索引。',
                                            confirmText: '确认删除',
                                            destructive: true,
                                          })
                                          if (ok) deleteDocMutation.mutate(doc.id)
                                        }}
                                      >
                                        删除
                                      </Button>
                                    </>
                                  )}
                                </div>
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </Panel>
            )}

            {activeTab === 'hit-testing' && (
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                <div className="space-y-4 lg:col-span-5">
                  <Panel className="p-5">
                    <div className="mb-3 text-sm font-semibold">召回测试（Hit Testing）</div>
                    <div className="space-y-4">
                      <Field label="源文本 / 测试问题" required>
                        <Textarea
                          rows={4}
                          value={hitQuery}
                          onChange={(event) => setHitQuery(event.target.value)}
                          placeholder="输入你想测试的用户提问，实时验证召回分段与相关性得分..."
                        />
                      </Field>

                      {dataset.provider === 'vendor' && dataset.indexing_technique === 'high_quality' && (
                        <Field label="检索模式">
                          <SegmentedControl
                            value={hitMethod}
                            onChange={(value) => setHitMethod(value as SearchMethod)}
                            options={[
                              { value: 'hybrid_search', label: '混合' },
                              { value: 'semantic_search', label: '向量' },
                              { value: 'full_text_search', label: '全文' },
                            ]}
                          />
                        </Field>
                      )}

                      <div className="grid grid-cols-2 gap-3">
                        <Field label="Top-K">
                          <Input
                            type="number"
                            value={String(hitTopK)}
                            onChange={(event) => setHitTopK(Number(event.target.value))}
                          />
                        </Field>
                        <Field label="Score 阈值">
                          <div className="flex items-center gap-2">
                            <Switch checked={hitThresholdEnabled} onChange={setHitThresholdEnabled} />
                            {hitThresholdEnabled && (
                              <Input
                                type="number"
                                step="0.05"
                                value={String(hitThreshold)}
                                onChange={(event) => setHitThreshold(Number(event.target.value))}
                              />
                            )}
                          </div>
                        </Field>
                      </div>

                      {hitMethod === 'hybrid_search' && dataset.indexing_technique === 'high_quality' && (
                        <Field label={`语义权重 ${hitVectorWeight.toFixed(2)} / 关键词权重 ${(1 - hitVectorWeight).toFixed(2)}`}>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={hitVectorWeight}
                            onChange={(event) => setHitVectorWeight(Number(event.target.value))}
                            className="w-full"
                          />
                        </Field>
                      )}

                      {allMetaFields.length > 0 && (
                        <div className="space-y-2 rounded-lg bg-[var(--color-surface-subtle)] p-3">
                          <div className="text-xs font-medium">元数据过滤条件（可选）</div>
                          <div className="grid grid-cols-3 gap-2">
                            <Select
                              value={hitFilterField}
                              onChange={(value) => setHitFilterField(String(value))}
                              options={[
                                { value: '', label: '不过滤' },
                                ...allMetaFields.map((field) => ({ value: field.name, label: field.name })),
                              ]}
                            />
                            <Select
                              value={hitFilterOp}
                              onChange={(value) => setHitFilterOp(String(value))}
                              options={[
                                { value: 'is', label: '等于' },
                                { value: 'contains', label: '包含' },
                                { value: 'not contains', label: '不包含' },
                                { value: '>', label: '大于' },
                                { value: '<', label: '小于' },
                              ]}
                            />
                            <Input
                              value={hitFilterValue}
                              onChange={(event) => setHitFilterValue(event.target.value)}
                              placeholder="条件值"
                            />
                          </div>
                        </div>
                      )}

                      <div className="flex justify-end">
                        <Button
                          variant="primary"
                          loading={hitTestingMutation.isPending}
                          disabled={!hitQuery.trim()}
                          onClick={() => hitTestingMutation.mutate()}
                        >
                          执行测试
                        </Button>
                      </div>
                    </div>
                  </Panel>

                  <Panel className="p-5">
                    <div className="mb-3 text-sm font-semibold">历史测试记录</div>
                    {(queryLogsQuery.data ?? []).length === 0 ? (
                      <div className="text-xs text-[var(--color-text-tertiary)]">暂无历史查询记录</div>
                    ) : (
                      <div className="max-h-64 space-y-2 overflow-y-auto">
                        {(queryLogsQuery.data ?? []).map((log) => (
                          <button
                            key={log.id}
                            type="button"
                            onClick={() => setHitQuery(log.content)}
                            className="flex w-full items-center justify-between rounded-lg border border-[var(--color-border-subtle)] px-3 py-2 text-left text-xs hover:border-[var(--color-accent)]"
                          >
                            <span className="truncate pr-2 text-[var(--color-text-primary)]">{log.content}</span>
                            <span className="shrink-0 text-[var(--color-text-tertiary)]">
                              {log.hit_count} 命中 · {log.latency_ms}ms
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </Panel>
                </div>

                <div className="lg:col-span-7">
                  <Panel className="p-5">
                    <div className="mb-3 text-sm font-semibold">召回结果（{hitResults.length} 条）</div>
                    {hitResults.length === 0 ? (
                      <div className="py-12 text-center text-xs text-[var(--color-text-tertiary)]">
                        在左侧输入查询词并点击「执行测试」，查看命中的分段、子块与相似度得分
                      </div>
                    ) : (
                      <div className="space-y-3">
                        {hitResults.map((record, index) => (
                          <div
                            key={`${record.segment_id}-${index}`}
                            className="space-y-2 rounded-xl border border-[var(--color-border)] p-4"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <div className="flex items-center gap-2 text-xs">
                                <Badge tone="blue">SCORE {record.score.toFixed(3)}</Badge>
                                <span className="font-medium text-[var(--color-text-primary)]">
                                  {record.document_name}
                                </span>
                                <span className="text-[var(--color-text-tertiary)]">#{record.position}</span>
                              </div>
                              {record.document_id && (
                                <Button
                                  size="small"
                                  variant="ghost"
                                  onClick={() => navigate(`/knowledge/${dataset.id}/documents/${record.document_id}`)}
                                >
                                  查看文档
                                </Button>
                              )}
                            </div>

                            <div className="whitespace-pre-wrap text-sm leading-6 text-[var(--color-text-primary)]">
                              {record.content}
                            </div>

                            {record.answer && (
                              <div className="rounded-lg bg-[var(--color-surface-subtle)] p-2.5 text-xs text-[var(--color-text-secondary)]">
                                标准答案：{record.answer}
                              </div>
                            )}

                            {record.child_chunks.length > 0 && (
                              <div className="space-y-1.5 border-t border-[var(--color-border-subtle)] pt-2">
                                <div className="text-xs font-medium text-[var(--color-accent)]">
                                  命中的子分段（{record.child_chunks.length}）
                                </div>
                                {record.child_chunks.map((child) => (
                                  <div
                                    key={child.id}
                                    className="rounded-md bg-[var(--color-accent-soft)] px-2.5 py-1.5 text-xs"
                                  >
                                    <span className="mr-2 tabular-nums text-[11px] font-semibold">
                                      [{child.score.toFixed(3)}]
                                    </span>
                                    <span>{child.content}</span>
                                  </div>
                                ))}
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </Panel>
                </div>
              </div>
            )}

            {activeTab === 'settings' && (
              <div className="space-y-5">
                <Panel className="p-5">
                  <div className="mb-3 text-sm font-semibold">基本与权限设置</div>
                  <div className="space-y-4">
                    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                      <Field label="知识库名称" required>
                        <Input value={editName} onChange={(event) => setEditName(event.target.value)} />
                      </Field>
                      <Field label="访问权限范围">
                        <Select
                          value={editPermission}
                          onChange={(value) => setEditPermission(value as DatasetPermission)}
                          options={[
                            { value: 'only_me', label: '仅自己可见' },
                            { value: 'project_members', label: '本项目所有有权限成员' },
                            { value: 'partial_members', label: '仅指定成员' },
                          ]}
                        />
                      </Field>
                    </div>
                    <Field label="描述">
                      <Textarea rows={2} value={editDesc} onChange={(event) => setEditDesc(event.target.value)} />
                    </Field>

                    {editPermission === 'partial_members' && permissionsQuery.data && (
                      <Field label="选择授权成员">
                        <div className="grid grid-cols-2 gap-2 rounded-lg border border-[var(--color-border)] p-3 md:grid-cols-3">
                          {permissionsQuery.data.project_members.map((member) => {
                            const memberName = member.display_name || member.username
                            return (
                              <label key={member.id} className="flex items-center gap-2 text-sm">
                                <Checkbox
                                  checked={selectedMemberIds.includes(member.id)}
                                  onChange={(checked) =>
                                    setSelectedMemberIds((prev) =>
                                      checked ? [...prev, member.id] : prev.filter((id) => id !== member.id),
                                    )
                                  }
                                />
                                <Avatar
                                  name={memberName}
                                  src={member.avatar_url}
                                  size={20}
                                  className="rounded-full"
                                />
                                <span className="truncate">{memberName}</span>
                              </label>
                            )
                          })}
                        </div>
                      </Field>
                    )}

                    <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                      <div className="flex items-center justify-between rounded-lg border border-[var(--color-border)] p-3">
                        <span className="text-sm">允许跨项目共享</span>
                        <Switch checked={editShared} onChange={setEditShared} />
                      </div>
                      <div className="flex items-center justify-between rounded-lg border border-[var(--color-border)] p-3">
                        <span className="text-sm">启用外部检索 API</span>
                        <Switch checked={editEnableApi} onChange={setEditEnableApi} />
                      </div>
                      <div className="flex items-center justify-between rounded-lg border border-[var(--color-border)] p-3">
                        <span className="text-sm">启用内置元数据字段</span>
                        <Switch checked={editBuiltInMeta} onChange={setEditBuiltInMeta} />
                      </div>
                    </div>
                  </div>
                </Panel>

                {dataset.provider === 'vendor' && (
                  <Panel className="p-5">
                    <div className="mb-3 text-sm font-semibold">索引与默认检索设置</div>
                    <div className="space-y-4">
                      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                        <Field label="索引模式">
                          <Select
                            value={editTechnique}
                            onChange={(value) => setEditTechnique(value as IndexingTechnique)}
                            options={[
                              { value: 'economy', label: '经济模式（BM25）' },
                              { value: 'high_quality', label: '高质量（Embedding）' },
                            ]}
                          />
                        </Field>
                        {editTechnique === 'high_quality' && (
                          <>
                            <Field label="Embedding 模型源">
                              <Select
                                value={editEmbedProvider}
                                onChange={(value) => {
                                  const next = String(value)
                                  setEditEmbedProvider(next)
                                  const first = embeddingProviders.find((item) => item.id === next)?.models[0] || ''
                                  setEditEmbedModel(first)
                                }}
                                options={embeddingProviders.map((item) => ({ value: item.id, label: item.name }))}
                              />
                            </Field>
                            <Field label="Embedding 模型">
                              <Select
                                value={editEmbedModel}
                                onChange={(value) => setEditEmbedModel(String(value))}
                                options={(
                                  embeddingProviders.find((item) => item.id === editEmbedProvider)?.models ?? []
                                ).map((model) => ({ value: model, label: model }))}
                              />
                            </Field>
                          </>
                        )}
                      </div>

                      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                        <Field label="默认检索方法">
                          <Select
                            value={editTechnique === 'economy' ? 'keyword_search' : editSearchMethod}
                            onChange={(value) => setEditSearchMethod(value as SearchMethod)}
                            options={
                              editTechnique === 'economy'
                                ? [{ value: 'keyword_search', label: '关键词检索（BM25）' }]
                                : [
                                    { value: 'hybrid_search', label: '混合检索' },
                                    { value: 'semantic_search', label: '向量检索' },
                                    { value: 'full_text_search', label: '全文检索' },
                                  ]
                            }
                          />
                        </Field>
                        <Field label="默认 Top-K">
                          <Input
                            type="number"
                            value={String(editTopK)}
                            onChange={(event) => setEditTopK(Number(event.target.value))}
                          />
                        </Field>
                        <Field label="默认分数阈值">
                          <div className="flex items-center gap-2">
                            <Switch checked={editScoreEnabled} onChange={setEditScoreEnabled} />
                            {editScoreEnabled && (
                              <Input
                                type="number"
                                step="0.05"
                                value={String(editScoreThreshold)}
                                onChange={(event) => setEditScoreThreshold(Number(event.target.value))}
                              />
                            )}
                          </div>
                        </Field>
                      </div>
                    </div>
                  </Panel>
                )}

                <Panel className="p-5">
                  <div className="mb-3 text-sm font-semibold">自定义元数据字段管理</div>
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-end gap-2">
                      <div className="w-60">
                        <Field label="新字段名称">
                          <Input
                            value={newMetaName}
                            onChange={(event) => setNewMetaName(event.target.value)}
                            placeholder="例如：module / version / env"
                          />
                        </Field>
                      </div>
                      <div className="w-40">
                        <Field label="字段类型">
                          <Select
                            value={newMetaType}
                            onChange={(value) => setNewMetaType(value as typeof newMetaType)}
                            options={[
                              { value: 'string', label: '字符串' },
                              { value: 'number', label: '数字' },
                              { value: 'time', label: '时间' },
                            ]}
                          />
                        </Field>
                      </div>
                      <Button
                        variant="secondary"
                        disabled={!newMetaName.trim()}
                        loading={addMetadataFieldMutation.isPending}
                        onClick={() => addMetadataFieldMutation.mutate()}
                      >
                        添加字段
                      </Button>
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {(metadataQuery.data?.custom_fields ?? []).map((field) => (
                        <div
                          key={field.id}
                          className="flex items-center gap-2 rounded-full border border-[var(--color-border)] px-3 py-1 text-xs"
                        >
                          <span>{field.name}</span>
                          <Badge tone="gray">{field.field_type}</Badge>
                          {dataset.can_manage && (
                            <button
                              type="button"
                              className="text-[var(--color-danger)]"
                              onClick={() => deleteMetadataFieldMutation.mutate(field.id)}
                            >
                              ×
                            </button>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                </Panel>

                {dataset.can_manage && (
                  <div className="flex justify-end">
                    <Button variant="primary" loading={saveSettingsMutation.isPending} onClick={() => saveSettingsMutation.mutate()}>
                      保存知识库设置
                    </Button>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </PageBody>

      <Dialog
        open={Boolean(metaModalDoc)}
        onOpenChange={(open) => {
          if (!open) setMetaModalDoc(null)
        }}
        title={`编辑元数据：${metaModalDoc?.name || ''}`}
      >
        <div className="space-y-3">
          {(metadataQuery.data?.custom_fields ?? []).length === 0 ? (
            <div className="text-xs text-[var(--color-text-secondary)]">
              请先在知识库「设置」页定义自定义元数据字段，再为文档赋值。
            </div>
          ) : (
            (metadataQuery.data?.custom_fields ?? []).map((field) => (
              <Field key={field.id} label={`${field.name} (${field.field_type})`}>
                <Input
                  value={metaDraft[field.name] ?? ''}
                  onChange={(event) =>
                    setMetaDraft((prev) => ({ ...prev, [field.name]: event.target.value }))
                  }
                />
              </Field>
            ))
          )}
          <div className="flex justify-end gap-2 pt-2">
            <Button variant="secondary" onClick={() => setMetaModalDoc(null)}>
              取消
            </Button>
            <Button
              variant="primary"
              loading={saveDocMetadataMutation.isPending}
              onClick={() => saveDocMetadataMutation.mutate()}
            >
              保存元数据
            </Button>
          </div>
        </div>
      </Dialog>
    </div>
  )
}
