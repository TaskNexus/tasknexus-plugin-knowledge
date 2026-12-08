import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useMemo, useState } from 'react'
import { useNavigate, useParams, useSearchParams } from 'react-router'
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Field,
  Input,
  PageBody,
  PageHeader,
  Panel,
  SegmentedControl,
  Select,
  Switch,
  Textarea,
  errorMessage,
  toast,
  useCurrentProjectId,
} from '@tasknexus/plugin-sdk'
import {
  knowledgeApi,
  knowledgeKeys,
  type BatchStatusItem,
  type ChunkPreviewResponse,
  type DocForm,
  type IndexingTechnique,
  type SearchMethod,
  type UploadedFileRecord,
} from '@/service/knowledge'

type SourceTab = 'upload_file' | 'manual_text' | 'feishu_doc' | 'gitlab_repo' | 'web_crawl'

export default function DatasetCreatePage() {
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const { datasetId: existingDatasetId } = useParams()
  const [searchParams] = useSearchParams()
  const currentProjectId = useCurrentProjectId()

  const optionsQuery = useQuery({
    queryKey: knowledgeKeys.options(),
    queryFn: knowledgeApi.getOptions,
  })
  const existingDatasetQuery = useQuery({
    queryKey: knowledgeKeys.dataset(existingDatasetId || ''),
    queryFn: () => knowledgeApi.getDataset(existingDatasetId!),
    enabled: Boolean(existingDatasetId),
  })

  const projects = (optionsQuery.data?.projects ?? []).filter((project) => project.can_manage)
  const embeddingProviders = optionsQuery.data?.embedding_providers ?? []
  const rerankProviders = optionsQuery.data?.rerank_providers ?? []

  const [step, setStep] = useState<1 | 2 | 3>(1)
  const [sourceTab, setSourceTab] = useState<SourceTab>('upload_file')

  const [projectId, setProjectId] = useState<string>(searchParams.get('projectId') || '')
  const resolvedProjectId = Number(
    existingDatasetQuery.data?.project_id || projectId || currentProjectId || projects[0]?.id || 0,
  )
  const [datasetName, setDatasetName] = useState('')
  const [datasetDesc, setDatasetDesc] = useState('')
  const [isShared, setIsShared] = useState(false)

  const [uploadedFiles, setUploadedFiles] = useState<UploadedFileRecord[]>([])
  const [uploading, setUploading] = useState(false)

  const [manualTitle, setManualTitle] = useState('')
  const [manualText, setManualText] = useState('')

  const [feishuLinksText, setFeishuLinksText] = useState('')
  const [feishuSpaceId, setFeishuSpaceId] = useState('')
  const [feishuWikiNodes, setFeishuWikiNodes] = useState<Array<{ obj_token: string; obj_type: string; title: string }>>([])
  const [selectedWikiTokens, setSelectedWikiTokens] = useState<string[]>([])

  const [gitlabRepoId, setGitlabRepoId] = useState<string>('')
  const [gitlabRef, setGitlabRef] = useState('')
  const [gitlabBranches, setGitlabBranches] = useState<string[]>([])
  const [gitlabEntries, setGitlabEntries] = useState<Array<{ path: string; name: string; type: string }>>([])
  const [selectedGitlabPaths, setSelectedGitlabPaths] = useState<string[]>([])

  const [webUrlsText, setWebUrlsText] = useState('')

  const [docForm, setDocForm] = useState<DocForm>('text_model')
  const [separator, setSeparator] = useState('\\n\\n')
  const [maxTokens, setMaxTokens] = useState(500)
  const [chunkOverlap, setChunkOverlap] = useState(50)
  const [parentMode, setParentMode] = useState<'paragraph' | 'full_doc'>('paragraph')
  const [subSeparator, setSubSeparator] = useState('\\n')
  const [subMaxTokens, setSubMaxTokens] = useState(200)
  const [subOverlap, setSubOverlap] = useState(20)
  const [removeExtraSpaces, setRemoveExtraSpaces] = useState(true)
  const [removeUrlsEmails, setRemoveUrlsEmails] = useState(false)

  const [indexingTechnique, setIndexingTechnique] = useState<IndexingTechnique>('economy')
  const [embeddingProvider, setEmbeddingProvider] = useState('')
  const [embeddingModel, setEmbeddingModel] = useState('')
  const [searchMethod, setSearchMethod] = useState<SearchMethod>('hybrid_search')
  const [rerankMode, setRerankMode] = useState<'weighted_score' | 'reranking_model'>('weighted_score')
  const [rerankProvider, setRerankProvider] = useState('')
  const [rerankModel, setRerankModel] = useState('')
  const [vectorWeight, setVectorWeight] = useState(0.7)
  const [topK, setTopK] = useState(4)
  const [scoreThresholdEnabled, setScoreThresholdEnabled] = useState(false)
  const [scoreThreshold, setScoreThreshold] = useState(0.5)

  const [previewResult, setPreviewResult] = useState<ChunkPreviewResponse | null>(null)
  const [createdDatasetId, setCreatedDatasetId] = useState<string>(existingDatasetId || '')
  const [batchId, setBatchId] = useState<string>('')
  const [batchItems, setBatchItems] = useState<BatchStatusItem[]>([])

  useEffect(() => {
    if (optionsQuery.data && !embeddingProvider) {
      const defProvider = optionsQuery.data.default_embedding_provider || embeddingProviders[0]?.id || ''
      const defModel =
        optionsQuery.data.default_embedding_model ||
        embeddingProviders.find((item) => item.id === defProvider)?.models[0] ||
        ''
      setEmbeddingProvider(defProvider)
      setEmbeddingModel(defModel)
      if (defProvider && !existingDatasetId) {
        setIndexingTechnique('high_quality')
      }
    }
  }, [optionsQuery.data, embeddingProvider, embeddingProviders, existingDatasetId])

  useEffect(() => {
    if (existingDatasetQuery.data) {
      setDocForm(existingDatasetQuery.data.doc_form)
      setIndexingTechnique(existingDatasetQuery.data.indexing_technique)
      setEmbeddingProvider(existingDatasetQuery.data.embedding_provider)
      setEmbeddingModel(existingDatasetQuery.data.embedding_model)
      setCreatedDatasetId(existingDatasetQuery.data.id)
    }
  }, [existingDatasetQuery.data])

  const gitlabReposQuery = useQuery({
    queryKey: ['knowledge-gitlab-repos', resolvedProjectId],
    queryFn: () => knowledgeApi.browseGitLabRepositories(resolvedProjectId),
    enabled: sourceTab === 'gitlab_repo' && resolvedProjectId > 0 && Boolean(optionsQuery.data?.integrations.gitlab_repositories),
  })

  const loadGitlabTree = async (repoId: string, ref = '') => {
    if (!resolvedProjectId || !repoId) return
    try {
      const result = await knowledgeApi.browseGitLabTree(resolvedProjectId, repoId, ref)
      setGitlabBranches(result.branches)
      if (!ref && result.branches.length > 0) {
        setGitlabRef(result.branches[0])
      }
      setGitlabEntries(result.entries.filter((entry) => entry.type === 'blob'))
    } catch (err) {
      toast.error(errorMessage(err))
    }
  }

  const loadFeishuWiki = async () => {
    if (!resolvedProjectId || !feishuSpaceId.trim()) {
      toast.error('请先填写飞书知识空间 space_id')
      return
    }
    try {
      const result = await knowledgeApi.browseFeishuWikiChildren(resolvedProjectId, feishuSpaceId.trim())
      setFeishuWikiNodes(result.nodes)
    } catch (err) {
      toast.error(errorMessage(err))
    }
  }

  const handleFileInput = async (files: FileList | null) => {
    if (!files || files.length === 0) return
    setUploading(true)
    try {
      const added: UploadedFileRecord[] = []
      for (const file of Array.from(files)) {
        const uploaded = await knowledgeApi.uploadFile(file, existingDatasetId)
        added.push(uploaded)
      }
      setUploadedFiles((prev) => [...prev, ...added])
      if (!datasetName && added[0]) {
        setDatasetName(added[0].file_name.replace(/\.[^.]+$/, ''))
      }
      toast.success(`已上传 ${added.length} 个文件`)
    } catch (err) {
      toast.error(errorMessage(err))
    } finally {
      setUploading(false)
    }
  }

  const buildProcessRule = () => ({
    mode: docForm === 'hierarchical_model' ? 'hierarchical' : 'custom',
    rules: {
      pre_processing_rules: [
        { id: 'remove_extra_spaces', enabled: removeExtraSpaces },
        { id: 'remove_urls_emails', enabled: removeUrlsEmails },
      ],
      segmentation: {
        separator,
        max_tokens: Number(maxTokens) || 500,
        chunk_overlap: Number(chunkOverlap) || 0,
      },
      parent_mode: parentMode,
      subchunk_segmentation: {
        separator: subSeparator,
        max_tokens: Number(subMaxTokens) || 200,
        chunk_overlap: Number(subOverlap) || 0,
      },
    },
  })

  const previewMutation = useMutation({
    mutationFn: () =>
      knowledgeApi.previewChunks({
        doc_form: docForm,
        process_rule: buildProcessRule(),
        relative_path: sourceTab === 'upload_file' ? uploadedFiles[0]?.relative_path || '' : '',
        text: sourceTab === 'manual_text' ? manualText : '',
        preview_limit: 20,
      }),
    onSuccess: (result) => setPreviewResult(result),
    onError: (err) => toast.error(errorMessage(err)),
  })

  const canProceedStep1 = useMemo(() => {
    if (!existingDatasetId && !resolvedProjectId) return false
    if (sourceTab === 'upload_file') return uploadedFiles.length > 0
    if (sourceTab === 'manual_text') return manualTitle.trim().length > 0 && manualText.trim().length > 0
    if (sourceTab === 'feishu_doc') return feishuLinksText.trim().length > 0 || selectedWikiTokens.length > 0
    if (sourceTab === 'gitlab_repo') return Boolean(gitlabRepoId) && selectedGitlabPaths.length > 0
    if (sourceTab === 'web_crawl') return webUrlsText.trim().length > 0
    return false
  }, [
    existingDatasetId,
    resolvedProjectId,
    sourceTab,
    uploadedFiles,
    manualTitle,
    manualText,
    feishuLinksText,
    selectedWikiTokens,
    gitlabRepoId,
    selectedGitlabPaths,
    webUrlsText,
  ])

  const submitMutation = useMutation({
    mutationFn: async () => {
      let targetDatasetId = existingDatasetId || ''
      if (!targetDatasetId) {
        const fallbackName =
          datasetName.trim() ||
          manualTitle.trim() ||
          uploadedFiles[0]?.file_name ||
          '新建知识库'
        const created = await knowledgeApi.createDataset({
          project_id: resolvedProjectId,
          name: fallbackName,
          description: datasetDesc.trim(),
          is_shared: isShared,
          indexing_technique: indexingTechnique,
          doc_form: docForm,
          embedding_provider: indexingTechnique === 'high_quality' ? embeddingProvider : '',
          embedding_model: indexingTechnique === 'high_quality' ? embeddingModel : '',
          retrieval_model: {
            search_method: indexingTechnique === 'economy' ? 'keyword_search' : searchMethod,
            reranking_enable: rerankMode === 'reranking_model' && Boolean(rerankProvider),
            reranking_mode: rerankMode,
            reranking_model: {
              reranking_provider_name: rerankProvider,
              reranking_model_name: rerankModel,
            },
            weights: {
              vector_weight: vectorWeight,
              keyword_weight: Number((1 - vectorWeight).toFixed(2)),
            },
            top_k: topK,
            score_threshold_enabled: scoreThresholdEnabled,
            score_threshold: scoreThreshold,
          },
        })
        targetDatasetId = created.id
      }

      const processRule = buildProcessRule()
      let batchResponse: { batch: string; documents: unknown[] }
      if (sourceTab === 'upload_file') {
        batchResponse = await knowledgeApi.createDocumentsByFile(targetDatasetId, {
          files: uploadedFiles,
          doc_form: docForm,
          process_rule: processRule,
        })
      } else if (sourceTab === 'manual_text') {
        batchResponse = await knowledgeApi.createDocumentByText(targetDatasetId, {
          name: manualTitle.trim(),
          text: manualText,
          doc_form: docForm,
          process_rule: processRule,
        })
      } else if (sourceTab === 'feishu_doc') {
        const lineItems = feishuLinksText
          .split('\n')
          .map((line) => line.trim())
          .filter(Boolean)
          .map((line) => ({ url_or_token: line }))
        const wikiItems = selectedWikiTokens.map((token) => {
          const matched = feishuWikiNodes.find((node) => node.obj_token === token)
          return { url_or_token: token, title: matched?.title || token }
        })
        batchResponse = await knowledgeApi.createDocumentsByFeishu(targetDatasetId, {
          items: [...lineItems, ...wikiItems],
          doc_form: docForm,
          process_rule: processRule,
        })
      } else if (sourceTab === 'gitlab_repo') {
        const repoMeta = (gitlabReposQuery.data?.items ?? []).find((repo) => String(repo.id) === gitlabRepoId)
        batchResponse = await knowledgeApi.createDocumentsByGitLab(targetDatasetId, {
          repository_id: gitlabRepoId,
          repository_name: repoMeta?.full_path || '',
          ref: gitlabRef,
          file_paths: selectedGitlabPaths,
          doc_form: docForm,
          process_rule: processRule,
        })
      } else {
        const urls = webUrlsText
          .split('\n')
          .map((line) => line.trim())
          .filter(Boolean)
        batchResponse = await knowledgeApi.createDocumentsByWeb(targetDatasetId, {
          urls,
          doc_form: docForm,
          process_rule: processRule,
        })
      }

      return { datasetId: targetDatasetId, batch: batchResponse.batch }
    },
    onSuccess: ({ datasetId, batch }) => {
      setCreatedDatasetId(datasetId)
      setBatchId(batch)
      setStep(3)
      void queryClient.invalidateQueries({ queryKey: knowledgeKeys.all })
    },
    onError: (err) => toast.error(errorMessage(err)),
  })

  useEffect(() => {
    if (step !== 3 || !createdDatasetId || !batchId) return
    let active = true
    const poll = async () => {
      try {
        const res = await knowledgeApi.getBatchStatus(createdDatasetId, batchId)
        if (!active) return
        setBatchItems(res.data)
        const allTerminal = res.data.every((item) =>
          ['completed', 'error', 'paused'].includes(item.indexing_status),
        )
        if (!allTerminal) {
          window.setTimeout(poll, 1500)
        }
      } catch {
        if (active) {
          window.setTimeout(poll, 2500)
        }
      }
    }
    void poll()
    return () => {
      active = false
    }
  }, [step, createdDatasetId, batchId])

  const selectedEmbeddingModels =
    embeddingProviders.find((item) => item.id === embeddingProvider)?.models ?? []
  const selectedRerankModels =
    rerankProviders.find((item) => item.id === rerankProvider)?.models ?? []

  return (
    <div className="flex h-full flex-col">
      <PageHeader
        title={existingDatasetId ? '添加文档' : '创建知识库'}
        description={`步骤 ${step} / 3：${step === 1 ? '选择数据源' : step === 2 ? '文本分段、清洗与索引设置' : '处理并完成'}`}
        actions={
          <Button
            variant="secondary"
            onClick={() => navigate(existingDatasetId ? `/knowledge/${existingDatasetId}` : '/knowledge')}
          >
            返回
          </Button>
        }
      />

      <PageBody>
        <div className="mb-6 flex items-center gap-3 text-sm">
          {[
            { num: 1, label: '1. 选择数据源' },
            { num: 2, label: '2. 分段与索引设置' },
            { num: 3, label: '3. 处理并完成' },
          ].map((item) => (
            <div
              key={item.num}
              className={`rounded-full px-3.5 py-1 font-medium ${
                step === item.num
                  ? 'bg-[var(--color-accent)] text-white'
                  : step > item.num
                    ? 'bg-[var(--color-success-soft)] text-[var(--color-success)]'
                    : 'bg-[var(--color-surface-subtle)] text-[var(--color-text-tertiary)]'
              }`}
            >
              {item.label}
            </div>
          ))}
        </div>

        {step === 1 && (
          <div className="space-y-5">
            {!existingDatasetId && (
              <Panel className="p-5">
                <div className="mb-3 text-sm font-semibold">知识库基本信息</div>
                <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                  <Field label="归属项目" required>
                    <Select
                      value={String(resolvedProjectId || '')}
                      onChange={(value) => setProjectId(String(value))}
                      options={projects.map((project) => ({ value: String(project.id), label: project.name }))}
                    />
                  </Field>
                  <Field label="知识库名称" required>
                    <Input
                      value={datasetName}
                      onChange={(event) => setDatasetName(event.target.value)}
                      placeholder="留空默认取首份文档名"
                    />
                  </Field>
                  <Field label="跨项目共享">
                    <div className="flex h-9 items-center gap-2">
                      <Switch checked={isShared} onChange={setIsShared} />
                      <span className="text-xs text-[var(--color-text-secondary)]">允许其他项目 AI 与 MCP 检索</span>
                    </div>
                  </Field>
                </div>
                <div className="mt-3">
                  <Field label="知识库描述">
                    <Input
                      value={datasetDesc}
                      onChange={(event) => setDatasetDesc(event.target.value)}
                      placeholder="简要描述知识内容，便于 AI Agent 判断是否需要检索"
                    />
                  </Field>
                </div>
              </Panel>
            )}

            <Panel className="p-5">
              <div className="mb-3 text-sm font-semibold">选择数据源</div>
              <div className="mb-4">
                <SegmentedControl
                  value={sourceTab}
                  onChange={(value) => setSourceTab(value as SourceTab)}
                  options={[
                    { value: 'upload_file', label: '本地文件' },
                    { value: 'manual_text', label: '手动文本' },
                    { value: 'feishu_doc', label: '飞书文档' },
                    { value: 'gitlab_repo', label: 'GitLab 仓库' },
                    { value: 'web_crawl', label: '网页 URL' },
                  ]}
                />
              </div>

              {sourceTab === 'upload_file' && (
                <div className="space-y-4">
                  <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-[var(--color-border)] p-8 text-center hover:border-[var(--color-accent)]">
                    <span className="icon-[ri--upload-cloud-2-line] mb-2 text-3xl text-[var(--color-accent)]" />
                    <div className="text-sm font-medium">点击选择或拖拽文件上传</div>
                    <div className="mt-1 text-xs text-[var(--color-text-tertiary)]">
                      支持 MD、TXT、PDF、DOCX、CSV、XLSX、HTML（可多选）
                    </div>
                    <input
                      type="file"
                      multiple
                      className="hidden"
                      accept=".md,.markdown,.mdx,.txt,.pdf,.docx,.csv,.xlsx,.html,.htm"
                      disabled={uploading}
                      onChange={(event) => void handleFileInput(event.target.files)}
                    />
                  </label>
                  {uploadedFiles.length > 0 && (
                    <div className="space-y-2">
                      {uploadedFiles.map((file) => (
                        <div
                          key={file.file_id}
                          className="flex items-center justify-between rounded-lg border border-[var(--color-border)] px-3 py-2 text-sm"
                        >
                          <div className="flex items-center gap-2">
                            <span className="icon-[ri--file-text-line] text-[var(--color-accent)]" />
                            <span>{file.file_name}</span>
                            <span className="text-xs text-[var(--color-text-tertiary)]">
                              ({(file.size_bytes / 1024).toFixed(1)} KB)
                            </span>
                          </div>
                          <Button
                            size="small"
                            variant="ghost"
                            onClick={() =>
                              setUploadedFiles((prev) => prev.filter((item) => item.file_id !== file.file_id))
                            }
                          >
                            移除
                          </Button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {sourceTab === 'manual_text' && (
                <div className="space-y-3">
                  <Field label="文档标题" required>
                    <Input
                      value={manualTitle}
                      onChange={(event) => setManualTitle(event.target.value)}
                      placeholder="例如：发版规范与回滚手册"
                    />
                  </Field>
                  <Field label="正文内容（支持 Markdown 或 Q&A 格式）" required>
                    <Textarea
                      rows={10}
                      value={manualText}
                      onChange={(event) => setManualText(event.target.value)}
                      placeholder="粘贴或输入知识内容..."
                    />
                  </Field>
                </div>
              )}

              {sourceTab === 'feishu_doc' && (
                <div className="space-y-4">
                  {!optionsQuery.data?.integrations.feishu_docs && (
                    <Alert tone="warning" title="未检测到飞书文档服务">
                      请确认已安装并启用支持 feishu.docs 服务的飞书插件。
                    </Alert>
                  )}
                  <Field label="飞书云文档 / 知识库链接或 Token（每行一个）">
                    <Textarea
                      rows={4}
                      value={feishuLinksText}
                      onChange={(event) => setFeishuLinksText(event.target.value)}
                      placeholder="https://xxx.feishu.cn/docx/xxxxx&#10;https://xxx.feishu.cn/wiki/yyyyy"
                    />
                  </Field>
                  <div className="rounded-lg border border-[var(--color-border)] p-3 space-y-3">
                    <div className="flex items-end gap-2">
                      <div className="flex-1">
                        <Field label="或按飞书知识空间 space_id 浏览导入">
                          <Input
                            value={feishuSpaceId}
                            onChange={(event) => setFeishuSpaceId(event.target.value)}
                            placeholder="输入飞书知识空间 ID"
                          />
                        </Field>
                      </div>
                      <Button variant="secondary" onClick={() => void loadFeishuWiki()}>
                        拉取节点
                      </Button>
                    </div>
                    {feishuWikiNodes.length > 0 && (
                      <div className="max-h-48 space-y-1.5 overflow-y-auto">
                        {feishuWikiNodes.map((node) => (
                          <label key={node.obj_token} className="flex items-center gap-2 text-sm">
                            <Checkbox
                              checked={selectedWikiTokens.includes(node.obj_token)}
                              onChange={(checked) =>
                                setSelectedWikiTokens((prev) =>
                                  checked
                                    ? [...prev, node.obj_token]
                                    : prev.filter((item) => item !== node.obj_token),
                                )
                              }
                            />
                            <span>{node.title}</span>
                            <Badge tone="gray">{node.obj_type}</Badge>
                          </label>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {sourceTab === 'gitlab_repo' && (
                <div className="space-y-4">
                  {!optionsQuery.data?.integrations.gitlab_repositories && (
                    <Alert tone="warning" title="未检测到 GitLab 文档服务">
                      请确认本项目已启用新版 GitLab 插件并配置了 Access Token。
                    </Alert>
                  )}
                  <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                    <Field label="选择 GitLab 仓库" required>
                      <Select
                        value={gitlabRepoId}
                        onChange={(value) => {
                          const next = String(value)
                          setGitlabRepoId(next)
                          setSelectedGitlabPaths([])
                          void loadGitlabTree(next)
                        }}
                        options={(gitlabReposQuery.data?.items ?? []).map((repo) => ({
                          value: String(repo.id),
                          label: repo.full_path,
                        }))}
                        placeholder="选择项目可见仓库"
                      />
                    </Field>
                    <Field label="分支">
                      <Select
                        value={gitlabRef}
                        onChange={(value) => {
                          const nextRef = String(value)
                          setGitlabRef(nextRef)
                          setSelectedGitlabPaths([])
                          void loadGitlabTree(gitlabRepoId, nextRef)
                        }}
                        options={gitlabBranches.map((branch) => ({ value: branch, label: branch }))}
                        placeholder="默认分支"
                      />
                    </Field>
                  </div>
                  {gitlabEntries.length > 0 && (
                    <div className="max-h-60 space-y-1.5 overflow-y-auto rounded-lg border border-[var(--color-border)] p-3">
                      {gitlabEntries.map((entry) => (
                        <label key={entry.path} className="flex items-center gap-2 text-sm">
                          <Checkbox
                            checked={selectedGitlabPaths.includes(entry.path)}
                            onChange={(checked) =>
                              setSelectedGitlabPaths((prev) =>
                                checked
                                  ? [...prev, entry.path]
                                  : prev.filter((item) => item !== entry.path),
                              )
                            }
                          />
                          <span className="font-mono text-xs">{entry.path}</span>
                        </label>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {sourceTab === 'web_crawl' && (
                <Field label="网页 URL 列表（每行一个，支持 HTTP/HTTPS）" required>
                  <Textarea
                    rows={6}
                    value={webUrlsText}
                    onChange={(event) => setWebUrlsText(event.target.value)}
                    placeholder="https://docs.example.com/guide/getting-started&#10;https://docs.example.com/api/overview"
                  />
                </Field>
              )}

              <div className="mt-5 flex justify-end">
                <Button variant="primary" disabled={!canProceedStep1 || uploading} onClick={() => setStep(2)}>
                  下一步：分段与索引设置
                </Button>
              </div>
            </Panel>
          </div>
        )}

        {step === 2 && (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            <div className="space-y-4 lg:col-span-7">
              <Panel className="p-5">
                <div className="mb-3 text-sm font-semibold">分段设置</div>
                <div className="space-y-4">
                  <Field label="分段模式">
                    <SegmentedControl
                      value={docForm}
                      onChange={(value) => setDocForm(value as DocForm)}
                      options={[
                        { value: 'text_model', label: '通用分段' },
                        { value: 'hierarchical_model', label: '父子分段' },
                        { value: 'qa_model', label: 'Q&A 分段' },
                      ]}
                    />
                  </Field>

                  {docForm === 'hierarchical_model' && (
                    <Field label="父块上下文模式">
                      <SegmentedControl
                        value={parentMode}
                        onChange={(value) => setParentMode(value as 'paragraph' | 'full_doc')}
                        options={[
                          { value: 'paragraph', label: '段落作为父块' },
                          { value: 'full_doc', label: '全文作为父块' },
                        ]}
                      />
                    </Field>
                  )}

                  {docForm !== 'qa_model' && (
                    <div className="grid grid-cols-3 gap-3">
                      <Field label="分段标识符">
                        <Input value={separator} onChange={(event) => setSeparator(event.target.value)} />
                      </Field>
                      <Field label="最大分段长度">
                        <Input
                          type="number"
                          value={String(maxTokens)}
                          onChange={(event) => setMaxTokens(Number(event.target.value))}
                        />
                      </Field>
                      <Field label="分段重叠长度">
                        <Input
                          type="number"
                          value={String(chunkOverlap)}
                          onChange={(event) => setChunkOverlap(Number(event.target.value))}
                        />
                      </Field>
                    </div>
                  )}

                  {docForm === 'hierarchical_model' && (
                    <div className="grid grid-cols-3 gap-3 rounded-lg bg-[var(--color-surface-subtle)] p-3">
                      <Field label="子块标识符">
                        <Input value={subSeparator} onChange={(event) => setSubSeparator(event.target.value)} />
                      </Field>
                      <Field label="子块最大长度">
                        <Input
                          type="number"
                          value={String(subMaxTokens)}
                          onChange={(event) => setSubMaxTokens(Number(event.target.value))}
                        />
                      </Field>
                      <Field label="子块重叠长度">
                        <Input
                          type="number"
                          value={String(subOverlap)}
                          onChange={(event) => setSubOverlap(Number(event.target.value))}
                        />
                      </Field>
                    </div>
                  )}

                  <div className="space-y-2 pt-1">
                    <div className="text-xs font-medium text-[var(--color-text-secondary)]">文本预处理规则</div>
                    <label className="flex items-center gap-2 text-sm">
                      <Checkbox checked={removeExtraSpaces} onChange={setRemoveExtraSpaces} />
                      <span>替换掉连续的空格、换行符和制表符</span>
                    </label>
                    <label className="flex items-center gap-2 text-sm">
                      <Checkbox checked={removeUrlsEmails} onChange={setRemoveUrlsEmails} />
                      <span>删除所有 URL 和电子邮件地址（自动保留 Markdown 链接与图片）</span>
                    </label>
                  </div>
                </div>
              </Panel>

              {!existingDatasetId && (
                <Panel className="p-5">
                  <div className="mb-3 text-sm font-semibold">索引方式与检索设置</div>
                  <div className="space-y-4">
                    <Field label="索引模式">
                      <SegmentedControl
                        value={indexingTechnique}
                        onChange={(value) => setIndexingTechnique(value as IndexingTechnique)}
                        options={[
                          { value: 'high_quality', label: '高质量（Embedding 向量 + 混合检索）' },
                          { value: 'economy', label: '经济模式（BM25 关键词检索）' },
                        ]}
                      />
                    </Field>

                    {indexingTechnique === 'high_quality' && (
                      <>
                        {embeddingProviders.length === 0 ? (
                          <Alert tone="warning" title="尚未配置 Embedding 模型">
                            请先前往「系统设置 → 知识库引擎」配置 Embedding 模型源，或先切换为经济模式。
                          </Alert>
                        ) : (
                          <div className="grid grid-cols-2 gap-3">
                            <Field label="Embedding 模型源">
                              <Select
                                value={embeddingProvider}
                                onChange={(value) => {
                                  const next = String(value)
                                  setEmbeddingProvider(next)
                                  const firstModel = embeddingProviders.find((item) => item.id === next)?.models[0] || ''
                                  setEmbeddingModel(firstModel)
                                }}
                                options={embeddingProviders.map((item) => ({ value: item.id, label: item.name }))}
                              />
                            </Field>
                            <Field label="Embedding 模型">
                              <Select
                                value={embeddingModel}
                                onChange={(value) => setEmbeddingModel(String(value))}
                                options={selectedEmbeddingModels.map((model) => ({ value: model, label: model }))}
                              />
                            </Field>
                          </div>
                        )}

                        <Field label="默认检索方式">
                          <SegmentedControl
                            value={searchMethod}
                            onChange={(value) => setSearchMethod(value as SearchMethod)}
                            options={[
                              { value: 'hybrid_search', label: '混合检索' },
                              { value: 'semantic_search', label: '向量检索' },
                              { value: 'full_text_search', label: '全文检索' },
                            ]}
                          />
                        </Field>

                        {searchMethod === 'hybrid_search' && (
                          <div className="space-y-3 rounded-lg bg-[var(--color-surface-subtle)] p-3">
                            <Field label="混合结果融合方式">
                              <SegmentedControl
                                value={rerankMode}
                                onChange={(value) => setRerankMode(value as typeof rerankMode)}
                                options={[
                                  { value: 'weighted_score', label: '权重设置（语义 + 关键词）' },
                                  { value: 'reranking_model', label: 'Rerank 模型精排' },
                                ]}
                              />
                            </Field>
                            {rerankMode === 'weighted_score' ? (
                              <Field label={`向量语义权重 ${vectorWeight.toFixed(2)} / 关键词权重 ${(1 - vectorWeight).toFixed(2)}`}>
                                <input
                                  type="range"
                                  min={0}
                                  max={1}
                                  step={0.05}
                                  value={vectorWeight}
                                  onChange={(event) => setVectorWeight(Number(event.target.value))}
                                  className="w-full"
                                />
                              </Field>
                            ) : (
                              <div className="grid grid-cols-2 gap-3">
                                <Field label="Rerank 模型源">
                                  <Select
                                    value={rerankProvider}
                                    onChange={(value) => {
                                      const next = String(value)
                                      setRerankProvider(next)
                                      setRerankModel(rerankProviders.find((item) => item.id === next)?.models[0] || '')
                                    }}
                                    options={rerankProviders.map((item) => ({ value: item.id, label: item.name }))}
                                    placeholder="选择 Rerank 源"
                                  />
                                </Field>
                                <Field label="Rerank 模型">
                                  <Select
                                    value={rerankModel}
                                    onChange={(value) => setRerankModel(String(value))}
                                    options={selectedRerankModels.map((model) => ({ value: model, label: model }))}
                                  />
                                </Field>
                              </div>
                            )}
                          </div>
                        )}
                      </>
                    )}

                    <div className="grid grid-cols-2 gap-3">
                      <Field label="默认召回数量（Top-K）">
                        <Input type="number" value={String(topK)} onChange={(event) => setTopK(Number(event.target.value))} />
                      </Field>
                      <Field label="分数阈值过滤">
                        <div className="flex items-center gap-2">
                          <Switch checked={scoreThresholdEnabled} onChange={setScoreThresholdEnabled} />
                          {scoreThresholdEnabled && (
                            <Input
                              type="number"
                              step="0.05"
                              value={String(scoreThreshold)}
                              onChange={(event) => setScoreThreshold(Number(event.target.value))}
                            />
                          )}
                        </div>
                      </Field>
                    </div>
                  </div>
                </Panel>
              )}

              <div className="flex items-center justify-between">
                <Button variant="secondary" onClick={() => setStep(1)}>
                  上一步
                </Button>
                <div className="flex items-center gap-2">
                  {(sourceTab === 'upload_file' || sourceTab === 'manual_text') && (
                    <Button variant="secondary" loading={previewMutation.isPending} onClick={() => previewMutation.mutate()}>
                      预览分段
                    </Button>
                  )}
                  <Button variant="primary" loading={submitMutation.isPending} onClick={() => submitMutation.mutate()}>
                    保存并开始处理
                  </Button>
                </div>
              </div>
            </div>

            <div className="lg:col-span-5">
              <Panel className="p-5">
                <div className="mb-3 text-sm font-semibold">分段预览</div>
                {!previewResult ? (
                  <div className="py-10 text-center text-xs text-[var(--color-text-tertiary)]">
                    点击左侧「预览分段」实时查看切分效果与预计分段数
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div className="flex flex-wrap gap-2 text-xs">
                      <Badge tone="blue">预计分段：{previewResult.total_segments}</Badge>
                      <Badge tone="gray">总字符：{previewResult.total_words}</Badge>
                      <Badge tone="accent">预估 Token：{previewResult.total_tokens}</Badge>
                    </div>
                    <div className="max-h-[540px] space-y-2.5 overflow-y-auto pr-1">
                      {previewResult.preview.map((chunk) => (
                        <div
                          key={chunk.position}
                          className="rounded-lg border border-[var(--color-border)] bg-[var(--color-surface)] p-3 text-xs"
                        >
                          <div className="mb-1.5 flex items-center justify-between text-[var(--color-text-tertiary)]">
                            <span>#{chunk.position}</span>
                            <span>{chunk.word_count} 字符</span>
                          </div>
                          <div className="whitespace-pre-wrap leading-5 text-[var(--color-text-primary)]">
                            {chunk.content}
                          </div>
                          {chunk.answer && (
                            <div className="mt-2 border-t border-[var(--color-border-subtle)] pt-2 text-[var(--color-text-secondary)]">
                              答：{chunk.answer}
                            </div>
                          )}
                          {chunk.child_chunks.length > 0 && (
                            <div className="mt-2 space-y-1 border-t border-[var(--color-border-subtle)] pt-2">
                              <div className="text-[11px] font-medium text-[var(--color-accent)]">
                                子分段 ({chunk.child_chunks.length})
                              </div>
                              {chunk.child_chunks.map((child) => (
                                <div
                                  key={child.position}
                                  className="rounded bg-[var(--color-surface-subtle)] px-2 py-1 text-[11px]"
                                >
                                  C-{child.position}: {child.content}
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </Panel>
            </div>
          </div>
        )}

        {step === 3 && (
          <Panel className="p-5">
            <div className="mb-3 text-sm font-semibold">文档索引进度</div>
            <div className="space-y-3">
              {batchItems.map((item) => (
                <div
                  key={item.id}
                  className="flex items-center justify-between rounded-lg border border-[var(--color-border)] p-3.5"
                >
                  <div className="min-w-0">
                    <div className="font-medium text-sm">{item.name}</div>
                    {item.error ? (
                      <div className="mt-1 text-xs text-[var(--color-danger)]">{item.error}</div>
                    ) : (
                      <div className="mt-0.5 text-xs text-[var(--color-text-secondary)]">
                        分段进度：{item.completed_segments} / {item.total_segments || '-'} · 字符数：{item.word_count}
                      </div>
                    )}
                  </div>
                  <Badge
                    tone={
                      item.indexing_status === 'completed'
                        ? 'green'
                        : item.indexing_status === 'error'
                          ? 'red'
                          : 'blue'
                    }
                  >
                    {item.indexing_status}
                  </Badge>
                </div>
              ))}
              <div className="flex justify-end pt-3">
                <Button variant="primary" onClick={() => navigate(`/knowledge/${createdDatasetId}`)}>
                  前往知识库文档列表
                </Button>
              </div>
            </div>
          </Panel>
        )}
      </PageBody>
    </div>
  )
}
