import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { useNavigate } from 'react-router'
import {
  Badge,
  Button,
  Card,
  CardGrid,
  Dialog,
  EmptyState,
  Field,
  Input,
  Loading,
  PageBody,
  PageHeader,
  SearchInput,
  SegmentedControl,
  Select,
  Switch,
  Textarea,
  confirm,
  errorMessage,
  formatRelative,
  toast,
  useCurrentProjectId,
} from '@tasknexus/plugin-sdk'
import {
  knowledgeApi,
  knowledgeKeys,
  type KnowledgeDataset,
} from '@/service/knowledge'

const DOC_FORM_LABELS: Record<string, string> = {
  text_model: '通用分段',
  hierarchical_model: '父子分段',
  qa_model: 'Q&A 分段',
}

const PERMISSION_LABELS: Record<string, string> = {
  only_me: '仅自己',
  project_members: '本项目成员',
  partial_members: '指定成员',
}

export default function DatasetListPage() {
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const currentProjectId = useCurrentProjectId()

  const optionsQuery = useQuery({
    queryKey: knowledgeKeys.options(),
    queryFn: knowledgeApi.getOptions,
  })
  const projects = optionsQuery.data?.projects ?? []
  const [selectedProjectId, setSelectedProjectId] = useState<string>('')
  const activeProjectId = useMemo(() => {
    if (selectedProjectId === 'all') return null
    if (selectedProjectId) return Number(selectedProjectId)
    if (currentProjectId) return currentProjectId
    return projects[0]?.id ?? null
  }, [selectedProjectId, currentProjectId, projects])

  const [scope, setScope] = useState<'all' | 'project' | 'shared' | 'external'>('all')
  const [keyword, setKeyword] = useState('')
  const [emptyModalOpen, setEmptyModalOpen] = useState(false)
  const [externalApiModalOpen, setExternalApiModalOpen] = useState(false)
  const [connectExternalOpen, setConnectExternalOpen] = useState(false)

  const [emptyName, setEmptyName] = useState('')
  const [emptyDesc, setEmptyDesc] = useState('')
  const [emptyProjectId, setEmptyProjectId] = useState<string>('')
  const [emptyTechnique, setEmptyTechnique] = useState<'economy' | 'high_quality'>('economy')
  const [emptyDocForm, setEmptyDocForm] = useState<'text_model' | 'hierarchical_model' | 'qa_model'>('text_model')
  const [emptyShared, setEmptyShared] = useState(false)

  const [apiName, setApiName] = useState('')
  const [apiEndpoint, setApiEndpoint] = useState('')
  const [apiKey, setApiKey] = useState('')
  const [apiDesc, setApiDesc] = useState('')

  const [extDatasetName, setExtDatasetName] = useState('')
  const [extDatasetDesc, setExtDatasetDesc] = useState('')
  const [extApiId, setExtApiId] = useState('')
  const [extKnowledgeId, setExtKnowledgeId] = useState('')

  const datasetsQuery = useQuery({
    queryKey: knowledgeKeys.datasets({ project_id: activeProjectId, scope, keyword }),
    queryFn: () =>
      knowledgeApi.listDatasets({
        project_id: activeProjectId ?? undefined,
        scope,
        keyword: keyword.trim() || undefined,
      }),
  })

  const externalApisQuery = useQuery({
    queryKey: knowledgeKeys.externalApis(activeProjectId),
    queryFn: () => knowledgeApi.listExternalApis(activeProjectId),
    enabled: externalApiModalOpen || connectExternalOpen,
  })

  const createEmptyMutation = useMutation({
    mutationFn: () => {
      const targetProjectId = Number(emptyProjectId || activeProjectId || projects[0]?.id || 0)
      return knowledgeApi.createDataset({
        project_id: targetProjectId,
        name: emptyName.trim(),
        description: emptyDesc.trim(),
        indexing_technique: emptyTechnique,
        doc_form: emptyDocForm,
        is_shared: emptyShared,
      })
    },
    onSuccess: (created) => {
      toast.success('空白知识库创建成功')
      setEmptyModalOpen(false)
      setEmptyName('')
      setEmptyDesc('')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.all })
      navigate(`/knowledge/${created.id}`)
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const deleteMutation = useMutation({
    mutationFn: (datasetId: string) => knowledgeApi.deleteDataset(datasetId),
    onSuccess: () => {
      toast.success('知识库已删除')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.all })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const createExternalApiMutation = useMutation({
    mutationFn: () =>
      knowledgeApi.createExternalApi({
        project_id: activeProjectId,
        name: apiName.trim(),
        description: apiDesc.trim(),
        endpoint: apiEndpoint.trim(),
        api_key: apiKey.trim(),
      }),
    onSuccess: () => {
      toast.success('外部知识库 API 已保存')
      setApiName('')
      setApiEndpoint('')
      setApiKey('')
      setApiDesc('')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.externalApis(activeProjectId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const deleteExternalApiMutation = useMutation({
    mutationFn: (apiId: string) => knowledgeApi.deleteExternalApi(apiId),
    onSuccess: () => {
      toast.success('外部知识库 API 已删除')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.externalApis(activeProjectId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const connectExternalMutation = useMutation({
    mutationFn: () =>
      knowledgeApi.createExternalDataset({
        project_id: activeProjectId || projects[0]?.id,
        name: extDatasetName.trim(),
        description: extDatasetDesc.trim(),
        external_knowledge_api_id: extApiId,
        external_knowledge_id: extKnowledgeId.trim(),
      }),
    onSuccess: (created) => {
      toast.success('已连接外部知识库')
      setConnectExternalOpen(false)
      setExtDatasetName('')
      setExtDatasetDesc('')
      setExtKnowledgeId('')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.all })
      navigate(`/knowledge/${created.id}`)
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const handleDelete = async (dataset: KnowledgeDataset) => {
    const confirmed = await confirm({
      title: `删除知识库「${dataset.name}」`,
      description: '删除后该知识库下的所有文档、分段及向量索引将被永久清理，无法恢复。',
      confirmText: '确认删除',
      destructive: true,
    })
    if (confirmed) {
      deleteMutation.mutate(dataset.id)
    }
  }

  const projectOptions = [
    { value: 'all', label: '全部可访问项目' },
    ...projects.map((project) => ({ value: String(project.id), label: project.name })),
  ]

  return (
    <div className="flex h-full flex-col">
      <PageHeader
        title="知识库"
        description="统一管理项目文档、多源同步与混合检索，供 AI 对话、Agent 与平台 MCP 随时召回。"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Button variant="secondary" onClick={() => setExternalApiModalOpen(true)}>
              <span className="icon-[ri--links-line] mr-1.5 text-base" />
              外部知识库 API
            </Button>
            <Button variant="secondary" onClick={() => setConnectExternalOpen(true)}>
              <span className="icon-[ri--plug-line] mr-1.5 text-base" />
              连接外部知识库
            </Button>
            <Button variant="secondary" onClick={() => setEmptyModalOpen(true)}>
              创建空白知识库
            </Button>
            <Button
              variant="primary"
              onClick={() =>
                navigate(
                  activeProjectId
                    ? `/knowledge/create?projectId=${activeProjectId}`
                    : '/knowledge/create',
                )
              }
            >
              <span className="icon-[ri--add-line] mr-1.5 text-base" />
              创建知识库
            </Button>
          </div>
        }
      />
      <PageBody>
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <div className="w-56">
              <Select
                value={selectedProjectId || (activeProjectId ? String(activeProjectId) : 'all')}
                onChange={(value) => setSelectedProjectId(String(value))}
                options={projectOptions}
              />
            </div>
            <SegmentedControl
              value={scope}
              onChange={(value) => setScope(value as typeof scope)}
              options={[
                { value: 'all', label: '全部可见' },
                { value: 'project', label: '本项目' },
                { value: 'shared', label: '跨项目共享' },
                { value: 'external', label: '外部知识库' },
              ]}
            />
          </div>
          <div className="w-64">
            <SearchInput
              value={keyword}
              onChange={setKeyword}
              placeholder="搜索知识库名称或描述..."
            />
          </div>
        </div>

        {datasetsQuery.isLoading ? (
          <Loading />
        ) : !datasetsQuery.data || datasetsQuery.data.length === 0 ? (
          <EmptyState
            icon="icon-[ri--book-open-line]"
            title="暂无知识库"
            description="上传本地文档、同步飞书或 GitLab 仓库，几分钟内即可构建面向 AI 与工作流的专属知识库。"
            action={
              <Button variant="primary" onClick={() => navigate('/knowledge/create')}>
                立即创建知识库
              </Button>
            }
          />
        ) : (
          <CardGrid>
            {datasetsQuery.data.map((dataset) => (
              <Card
                key={dataset.id}
                interactive
                onClick={() => navigate(`/knowledge/${dataset.id}`)}
                className="flex flex-col justify-between gap-4 p-5"
              >
                <div className="space-y-2.5">
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2.5">
                      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[var(--color-accent-soft)] text-[var(--color-accent)]">
                        <span
                          className={
                            dataset.provider === 'external'
                              ? 'icon-[ri--global-line] text-lg'
                              : 'icon-[ri--book-open-line] text-lg'
                          }
                        />
                      </div>
                      <div className="min-w-0">
                        <div className="truncate font-medium text-[var(--color-text-primary)]">
                          {dataset.name}
                        </div>
                        <div className="text-xs text-[var(--color-text-tertiary)]">
                          {dataset.project_name || `项目 #${dataset.project_id}`} · {PERMISSION_LABELS[dataset.permission]}
                        </div>
                      </div>
                    </div>
                    {dataset.can_manage && (
                      <Button
                        size="small"
                        variant="ghost"
                        onClick={(event) => {
                          event.stopPropagation()
                          void handleDelete(dataset)
                        }}
                      >
                        <span className="icon-[ri--delete-bin-line] text-sm text-[var(--color-danger)]" />
                      </Button>
                    )}
                  </div>

                  <p className="line-clamp-2 min-h-[2.5rem] text-xs leading-5 text-[var(--color-text-secondary)]">
                    {dataset.description || '暂无知识库描述'}
                  </p>

                  <div className="flex flex-wrap items-center gap-1.5">
                    {dataset.provider === 'external' ? (
                      <Badge tone="violet">外部知识库</Badge>
                    ) : (
                      <>
                        <Badge tone={dataset.indexing_technique === 'high_quality' ? 'blue' : 'gray'}>
                          {dataset.indexing_technique === 'high_quality' ? '高质量' : '经济模式'}
                        </Badge>
                        <Badge tone="accent">{DOC_FORM_LABELS[dataset.doc_form] || dataset.doc_form}</Badge>
                      </>
                    )}
                    {dataset.is_shared && <Badge tone="green">跨项目共享</Badge>}
                  </div>
                </div>

                <div className="flex items-center justify-between border-t border-[var(--color-border-subtle)] pt-3 text-xs text-[var(--color-text-tertiary)]">
                  <span>
                    {dataset.provider === 'external'
                      ? dataset.external_knowledge_info?.external_knowledge_api_name || '外部接口'
                      : `${dataset.document_count} 篇文档 · ${dataset.word_count.toLocaleString()} 字符`}
                  </span>
                  <span>{formatRelative(dataset.updated_at)}</span>
                </div>
              </Card>
            ))}
          </CardGrid>
        )}
      </PageBody>

      <Dialog open={emptyModalOpen} onOpenChange={setEmptyModalOpen} title="创建空白知识库">
        <div className="space-y-4">
          <Field label="归属项目" required>
            <Select
              value={emptyProjectId || String(activeProjectId || projects[0]?.id || '')}
              onChange={(value) => setEmptyProjectId(String(value))}
              options={projects.filter((project) => project.can_manage).map((project) => ({
                value: String(project.id),
                label: project.name,
              }))}
            />
          </Field>
          <Field label="知识库名称" required>
            <Input
              value={emptyName}
              onChange={(event) => setEmptyName(event.target.value)}
              placeholder="例如：项目架构与运维手册"
            />
          </Field>
          <Field label="描述">
            <Textarea
              rows={3}
              value={emptyDesc}
              onChange={(event) => setEmptyDesc(event.target.value)}
              placeholder="说明该知识库包含的内容，帮助 AI 决定何时检索它。"
            />
          </Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="索引模式">
              <Select
                value={emptyTechnique}
                onChange={(value) => setEmptyTechnique(value as 'economy' | 'high_quality')}
                options={[
                  { value: 'economy', label: '经济模式（BM25 关键词）' },
                  { value: 'high_quality', label: '高质量（Embedding 向量+混合）' },
                ]}
              />
            </Field>
            <Field label="分段结构">
              <Select
                value={emptyDocForm}
                onChange={(value) => setEmptyDocForm(value as typeof emptyDocForm)}
                options={[
                  { value: 'text_model', label: '通用分段' },
                  { value: 'hierarchical_model', label: '父子分段' },
                  { value: 'qa_model', label: 'Q&A 分段' },
                ]}
              />
            </Field>
          </div>
          <div className="flex items-center justify-between rounded-lg border border-[var(--color-border)] p-3">
            <div>
              <div className="text-sm font-medium">允许跨项目共享</div>
              <div className="text-xs text-[var(--color-text-secondary)]">开启后，其他项目的 AI 对话和 MCP 也可引用该知识库。</div>
            </div>
            <Switch checked={emptyShared} onChange={setEmptyShared} />
          </div>
          <div className="flex justify-end gap-2 pt-2">
            <Button variant="secondary" onClick={() => setEmptyModalOpen(false)}>
              取消
            </Button>
            <Button
              variant="primary"
              loading={createEmptyMutation.isPending}
              disabled={!emptyName.trim()}
              onClick={() => createEmptyMutation.mutate()}
            >
              创建
            </Button>
          </div>
        </div>
      </Dialog>

      <Dialog open={externalApiModalOpen} onOpenChange={setExternalApiModalOpen} title="外部知识库 API 管理（Dify 兼容协议）">
        <div className="space-y-4">
          <div className="space-y-3 rounded-lg border border-[var(--color-border)] p-3">
            <div className="text-sm font-medium">新增外部知识库 API</div>
            <div className="grid grid-cols-2 gap-3">
              <Field label="名称" required>
                <Input value={apiName} onChange={(event) => setApiName(event.target.value)} placeholder="例如：公司内部 Dify 知识库" />
              </Field>
              <Field label="API Key">
                <Input value={apiKey} onChange={(event) => setApiKey(event.target.value)} placeholder="Bearer Token（可选）" type="password" />
              </Field>
            </div>
            <Field label="Endpoint" required>
              <Input value={apiEndpoint} onChange={(event) => setApiEndpoint(event.target.value)} placeholder="https://example.com/api/public/knowledge" />
            </Field>
            <Field label="备注">
              <Input value={apiDesc} onChange={(event) => setApiDesc(event.target.value)} placeholder="可选说明" />
            </Field>
            <div className="flex justify-end">
              <Button
                variant="primary"
                size="small"
                loading={createExternalApiMutation.isPending}
                disabled={!apiName.trim() || !apiEndpoint.trim()}
                onClick={() => createExternalApiMutation.mutate()}
              >
                添加 API
              </Button>
            </div>
          </div>

          <div className="space-y-2">
            <div className="text-sm font-medium">已配置列表</div>
            {(externalApisQuery.data ?? []).length === 0 ? (
              <div className="rounded-lg border border-dashed border-[var(--color-border)] p-4 text-center text-xs text-[var(--color-text-tertiary)]">
                暂未配置外部知识库 API
              </div>
            ) : (
              (externalApisQuery.data ?? []).map((api) => (
                <div
                  key={api.id}
                  className="flex items-center justify-between rounded-lg border border-[var(--color-border)] p-3"
                >
                  <div className="min-w-0">
                    <div className="font-medium text-sm">{api.name}</div>
                    <div className="truncate text-xs text-[var(--color-text-secondary)]">{api.endpoint}</div>
                    <div className="text-xs text-[var(--color-text-tertiary)]">已绑定 {api.bindings.length} 个知识库</div>
                  </div>
                  <Button
                    size="small"
                    variant="ghost"
                    onClick={() => deleteExternalApiMutation.mutate(api.id)}
                  >
                    删除
                  </Button>
                </div>
              ))
            )}
          </div>
        </div>
      </Dialog>

      <Dialog open={connectExternalOpen} onOpenChange={setConnectExternalOpen} title="连接外部知识库">
        <div className="space-y-4">
          <Field label="知识库名称" required>
            <Input value={extDatasetName} onChange={(event) => setExtDatasetName(event.target.value)} placeholder="例如：客服 FAQ 外部库" />
          </Field>
          <Field label="描述">
            <Textarea rows={2} value={extDatasetDesc} onChange={(event) => setExtDatasetDesc(event.target.value)} />
          </Field>
          <Field label="外部知识库 API" required>
            <Select
              value={extApiId}
              onChange={(value) => setExtApiId(String(value))}
              options={(externalApisQuery.data ?? []).map((api) => ({ value: api.id, label: `${api.name} (${api.endpoint})` }))}
              placeholder="选择已配置的外部 API"
            />
          </Field>
          <Field label="External Knowledge ID" required>
            <Input value={extKnowledgeId} onChange={(event) => setExtKnowledgeId(event.target.value)} placeholder="远端系统的 knowledge_id" />
          </Field>
          <div className="flex justify-end gap-2 pt-2">
            <Button variant="secondary" onClick={() => setConnectExternalOpen(false)}>
              取消
            </Button>
            <Button
              variant="primary"
              loading={connectExternalMutation.isPending}
              disabled={!extDatasetName.trim() || !extApiId || !extKnowledgeId.trim()}
              onClick={() => connectExternalMutation.mutate()}
            >
              连接
            </Button>
          </div>
        </div>
      </Dialog>
    </div>
  )
}
