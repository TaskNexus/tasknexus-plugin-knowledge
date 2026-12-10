import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { useNavigate, useParams } from 'react-router'
import {
  Badge,
  Button,
  Dialog,
  EmptyState,
  Field,
  Input,
  Loading,
  PageBody,
  PageHeader,
  Panel,
  SearchInput,
  Switch,
  Textarea,
  confirm,
  errorMessage,
  formatDateTime,
  toast,
} from '@tasknexus/plugin-sdk'
import { knowledgeApi, knowledgeKeys, type KnowledgeSegment } from '@/service/knowledge'

export default function DocumentSegmentsPage() {
  const { datasetId = '', documentId = '' } = useParams()
  const navigate = useNavigate()
  const queryClient = useQueryClient()

  const [keyword, setKeyword] = useState('')
  const [segmentModalOpen, setSegmentModalOpen] = useState(false)
  const [editingSegment, setEditingSegment] = useState<KnowledgeSegment | null>(null)
  const [segContent, setSegContent] = useState('')
  const [segAnswer, setSegAnswer] = useState('')
  const [segKeywordsText, setSegKeywordsText] = useState('')

  const [childDraftMap, setChildDraftMap] = useState<Record<string, string>>({})

  const datasetQuery = useQuery({
    queryKey: knowledgeKeys.dataset(datasetId),
    queryFn: () => knowledgeApi.getDataset(datasetId),
    enabled: Boolean(datasetId),
  })

  const documentQuery = useQuery({
    queryKey: knowledgeKeys.document(datasetId, documentId),
    queryFn: () => knowledgeApi.getDocument(datasetId, documentId),
    enabled: Boolean(datasetId && documentId),
  })

  const segmentsQuery = useQuery({
    queryKey: knowledgeKeys.segments(datasetId, documentId, { keyword }),
    queryFn: () =>
      knowledgeApi.listSegments(datasetId, documentId, {
        keyword: keyword.trim() || undefined,
      }),
    enabled: Boolean(datasetId && documentId),
  })

  const saveSegmentMutation = useMutation({
    mutationFn: () => {
      const keywords = segKeywordsText
        .split(',')
        .map((item) => item.trim())
        .filter(Boolean)
      if (editingSegment) {
        return knowledgeApi.updateSegment(datasetId, documentId, editingSegment.id, {
          content: segContent.trim(),
          answer: segAnswer.trim(),
          keywords,
        })
      }
      return knowledgeApi.createSegment(datasetId, documentId, {
        content: segContent.trim(),
        answer: segAnswer.trim(),
        keywords,
      })
    },
    onSuccess: () => {
      toast.success(editingSegment ? '分段已更新并重新索引' : '新分段已创建并建立索引')
      setSegmentModalOpen(false)
      setEditingSegment(null)
      setSegContent('')
      setSegAnswer('')
      setSegKeywordsText('')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.segments(datasetId, documentId) })
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.document(datasetId, documentId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const toggleSegmentMutation = useMutation({
    mutationFn: ({ segmentId, enabled }: { segmentId: string; enabled: boolean }) =>
      knowledgeApi.updateSegment(datasetId, documentId, segmentId, { enabled }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.segments(datasetId, documentId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const deleteSegmentMutation = useMutation({
    mutationFn: (segmentId: string) => knowledgeApi.deleteSegment(datasetId, documentId, segmentId),
    onSuccess: () => {
      toast.success('分段已删除')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.segments(datasetId, documentId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const addChildMutation = useMutation({
    mutationFn: ({ segmentId, content }: { segmentId: string; content: string }) =>
      knowledgeApi.createChildChunk(datasetId, documentId, segmentId, content),
    onSuccess: (_, variables) => {
      toast.success('子分段已添加并同步向量索引')
      setChildDraftMap((prev) => ({ ...prev, [variables.segmentId]: '' }))
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.segments(datasetId, documentId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  const deleteChildMutation = useMutation({
    mutationFn: ({ segmentId, childId }: { segmentId: string; childId: string }) =>
      knowledgeApi.deleteChildChunk(datasetId, documentId, segmentId, childId),
    onSuccess: () => {
      toast.success('子分段已删除')
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.segments(datasetId, documentId) })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  if (documentQuery.isLoading || !documentQuery.data) {
    return <Loading />
  }

  const doc = documentQuery.data
  const canManage = Boolean(datasetQuery.data?.can_manage)

  const openCreateModal = () => {
    setEditingSegment(null)
    setSegContent('')
    setSegAnswer('')
    setSegKeywordsText('')
    setSegmentModalOpen(true)
  }

  const openEditModal = (segment: KnowledgeSegment) => {
    setEditingSegment(segment)
    setSegContent(segment.content)
    setSegAnswer(segment.answer)
    setSegKeywordsText((segment.keywords || []).join(', '))
    setSegmentModalOpen(true)
  }

  return (
    <div className="flex h-full flex-col">
      <PageHeader
        title={doc.name}
        description={`共 ${doc.segment_count} 个分段 · ${doc.word_count.toLocaleString()} 字符 · 命中 ${doc.hit_count} 次`}
        actions={
          <div className="flex items-center gap-2">
            <Button variant="secondary" onClick={() => navigate(`/knowledge/${datasetId}`)}>
              返回文档列表
            </Button>
            {canManage && (
              <Button variant="primary" onClick={openCreateModal}>
                <span className="icon-[ri--add-line] mr-1.5 text-base" />
                新增分段
              </Button>
            )}
          </div>
        }
      />

      <PageBody>
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="space-y-4 lg:col-span-9">
            <div className="flex items-center justify-between gap-3">
              <div className="w-72">
                <SearchInput
                  value={keyword}
                  onChange={setKeyword}
                  placeholder="搜索分段内容..."
                />
              </div>
              <Badge tone="blue">{segmentsQuery.data?.length ?? 0} 个分段</Badge>
            </div>

            {segmentsQuery.isLoading ? (
              <Loading />
            ) : !segmentsQuery.data || segmentsQuery.data.length === 0 ? (
              <EmptyState icon="icon-[ri--article-line]" title="暂无分段" description="可点击右上角手动新增分段。" />
            ) : (
              <div className="space-y-3">
                {segmentsQuery.data.map((segment) => (
                  <div
                    key={segment.id}
                    className="space-y-3 rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-4"
                  >
                    <div className="flex items-center justify-between gap-2 text-xs text-[var(--color-text-tertiary)]">
                      <div className="flex items-center gap-2">
                        <Badge tone="gray">#{segment.position}</Badge>
                        <span>{segment.word_count} 字符</span>
                        <span>· 命中 {segment.hit_count} 次</span>
                        <Badge tone={segment.enabled ? 'green' : 'gray'}>
                          {segment.enabled ? '已启用' : '已禁用'}
                        </Badge>
                      </div>
                      {canManage && (
                        <div className="flex items-center gap-2">
                          <Switch
                            checked={segment.enabled}
                            onChange={(checked) =>
                              toggleSegmentMutation.mutate({ segmentId: segment.id, enabled: checked })
                            }
                          />
                          <Button size="small" variant="ghost" onClick={() => openEditModal(segment)}>
                            编辑
                          </Button>
                          <Button
                            size="small"
                            variant="ghost"
                            onClick={async () => {
                              const ok = await confirm({
                                title: `删除分段 #${segment.position}`,
                                description: '删除后将同步移除该分段的向量与关键词索引。',
                                confirmText: '删除',
                                destructive: true,
                              })
                              if (ok) deleteSegmentMutation.mutate(segment.id)
                            }}
                          >
                            删除
                          </Button>
                        </div>
                      )}
                    </div>

                    <div className="whitespace-pre-wrap text-sm leading-6 text-[var(--color-text-primary)]">
                      {segment.content}
                    </div>

                    {segment.answer && (
                      <div className="rounded-lg bg-[var(--color-surface-subtle)] p-3 text-xs text-[var(--color-text-secondary)]">
                        答：{segment.answer}
                      </div>
                    )}

                    {segment.keywords.length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {segment.keywords.map((kw) => (
                          <Badge key={kw} tone="accent">
                            {kw}
                          </Badge>
                        ))}
                      </div>
                    )}

                    {doc.doc_form === 'hierarchical_model' && (
                      <div className="space-y-2 border-t border-[var(--color-border-subtle)] pt-3">
                        <div className="text-xs font-medium text-[var(--color-text-secondary)]">
                          子分段（Child Chunks：{segment.child_chunks.length}）
                        </div>
                        <div className="space-y-1.5">
                          {segment.child_chunks.map((child) => (
                            <div
                              key={child.id}
                              className="flex items-start justify-between gap-2 rounded-lg bg-[var(--color-surface-subtle)] px-3 py-2 text-xs"
                            >
                              <div className="min-w-0">
                                <span className="mr-1.5 tabular-nums text-[var(--color-accent)]">
                                  C-{child.position}
                                </span>
                                <span className="whitespace-pre-wrap">{child.content}</span>
                              </div>
                              {canManage && (
                                <Button
                                  size="small"
                                  variant="ghost"
                                  onClick={() =>
                                    deleteChildMutation.mutate({ segmentId: segment.id, childId: child.id })
                                  }
                                >
                                  删除
                                </Button>
                              )}
                            </div>
                          ))}
                        </div>
                        {canManage && (
                          <div className="flex gap-2 pt-1">
                            <Input
                              value={childDraftMap[segment.id] || ''}
                              onChange={(event) =>
                                setChildDraftMap((prev) => ({ ...prev, [segment.id]: event.target.value }))
                              }
                              placeholder="添加自定义子分段用于细粒度召回..."
                            />
                            <Button
                              size="small"
                              variant="secondary"
                              disabled={!(childDraftMap[segment.id] || '').trim()}
                              onClick={() =>
                                addChildMutation.mutate({
                                  segmentId: segment.id,
                                  content: (childDraftMap[segment.id] || '').trim(),
                                })
                              }
                            >
                              添加子块
                            </Button>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="space-y-4 lg:col-span-3">
            <Panel className="p-5">
              <div className="mb-3 text-sm font-semibold">文档技术参数</div>
              <dl className="space-y-2 text-xs">
                <div className="flex justify-between">
                  <dt className="text-[var(--color-text-tertiary)]">分段模式</dt>
                  <dd>{doc.doc_form}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[var(--color-text-tertiary)]">数据来源</dt>
                  <dd>{doc.data_source_type}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[var(--color-text-tertiary)]">Token 估算</dt>
                  <dd>{doc.tokens}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[var(--color-text-tertiary)]">索引耗时</dt>
                  <dd>{doc.indexing_latency !== null ? `${doc.indexing_latency}s` : '-'}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-[var(--color-text-tertiary)]">创建时间</dt>
                  <dd>{formatDateTime(doc.created_at)}</dd>
                </div>
                {doc.last_synced_at && (
                  <div className="flex justify-between">
                    <dt className="text-[var(--color-text-tertiary)]">最近同步</dt>
                    <dd>{formatDateTime(doc.last_synced_at)}</dd>
                  </div>
                )}
              </dl>
            </Panel>

            <Panel className="p-5">
              <div className="mb-3 text-sm font-semibold">文档元数据</div>
              {Object.keys(doc.doc_metadata || {}).length === 0 ? (
                <div className="text-xs text-[var(--color-text-tertiary)]">暂无元数据赋值</div>
              ) : (
                <dl className="space-y-1.5 text-xs">
                  {Object.entries(doc.doc_metadata).map(([key, value]) => (
                    <div key={key} className="flex justify-between gap-2">
                      <dt className="text-[var(--color-text-tertiary)]">{key}</dt>
                      <dd className="truncate font-medium">{String(value ?? '')}</dd>
                    </div>
                  ))}
                </dl>
              )}
            </Panel>
          </div>
        </div>
      </PageBody>

      <Dialog
        open={segmentModalOpen}
        onOpenChange={setSegmentModalOpen}
        title={editingSegment ? `编辑分段 #${editingSegment.position}` : '新增分段'}
      >
        <div className="space-y-4">
          <Field label={doc.doc_form === 'qa_model' ? '问题内容' : '分段正文'} required>
            <Textarea rows={6} value={segContent} onChange={(event) => setSegContent(event.target.value)} />
          </Field>
          {doc.doc_form === 'qa_model' && (
            <Field label="标准答案">
              <Textarea rows={4} value={segAnswer} onChange={(event) => setSegAnswer(event.target.value)} />
            </Field>
          )}
          <Field label="关键词（逗号分隔，留空自动提取）">
            <Input
              value={segKeywordsText}
              onChange={(event) => setSegKeywordsText(event.target.value)}
              placeholder="例如：部署, 回滚, Kubernetes"
            />
          </Field>
          <div className="flex justify-end gap-2 pt-2">
            <Button variant="secondary" onClick={() => setSegmentModalOpen(false)}>
              取消
            </Button>
            <Button
              variant="primary"
              loading={saveSegmentMutation.isPending}
              disabled={!segContent.trim()}
              onClick={() => saveSegmentMutation.mutate()}
            >
              保存并索引
            </Button>
          </div>
        </div>
      </Dialog>
    </div>
  )
}
