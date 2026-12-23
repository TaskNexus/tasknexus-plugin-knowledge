import React from 'react'

export function definePlugin<T>(plugin: T): T {
  return plugin
}

export const http = {
  get: vi.fn(),
  post: vi.fn(),
  patch: vi.fn(),
  put: vi.fn(),
  delete: vi.fn(),
}

export function errorMessage(error: unknown, fallback = '操作失败'): string {
  if (error instanceof Error && error.message) return error.message
  return fallback
}

export function formatDateTime(value: string) {
  return value
}

export function formatRelative(value: string) {
  return value
}

export const pluginKeys = {
  globalConfig: (pluginId: string) => ['platform-plugins', 'global-config', pluginId] as const,
}

export const pluginsApi = {
  getGlobalConfig: vi.fn(),
  updateGlobalConfig: vi.fn(),
}

export const toast = { success: vi.fn(), error: vi.fn(), warning: vi.fn(), info: vi.fn() }
export const confirm = vi.fn().mockResolvedValue(true)

export function useCurrentProjectId() {
  return 1
}

const passthrough = (name: string) => {
  const Component = ({ children }: { children?: React.ReactNode }) =>
    React.createElement('div', { 'data-mock': name }, children)
  Component.displayName = name
  return Component
}

export function Alert({
  children,
  title,
  action,
  tone,
}: {
  children?: React.ReactNode
  title?: React.ReactNode
  action?: React.ReactNode
  tone?: string
}) {
  return React.createElement(
    'div',
    { role: 'alert', 'data-tone': tone },
    title ? React.createElement('strong', null, title) : null,
    children,
    action,
  )
}

export function Badge({ children }: { children?: React.ReactNode; tone?: string }) {
  return React.createElement('span', null, children)
}

export function Button({
  children,
  onClick,
  disabled,
  loading,
}: {
  children?: React.ReactNode
  onClick?: () => void
  disabled?: boolean
  loading?: boolean
  size?: string
  variant?: string
  tone?: string
}) {
  return React.createElement(
    'button',
    { type: 'button', disabled: disabled || loading, 'data-loading': String(Boolean(loading)), onClick },
    children,
  )
}

export const Card = passthrough('Card')
export const CardGrid = passthrough('CardGrid')
export const Checkbox = passthrough('Checkbox')
export const Dialog = passthrough('Dialog')

export function EmptyState({
  title,
  description,
  action,
}: {
  icon?: string
  title: React.ReactNode
  description?: React.ReactNode
  action?: React.ReactNode
}) {
  return React.createElement(
    'div',
    { 'data-testid': 'empty-state' },
    React.createElement('div', null, title),
    description ? React.createElement('p', null, description) : null,
    action,
  )
}

export function Field({
  label,
  children,
}: {
  label?: React.ReactNode
  required?: boolean
  children?: React.ReactNode
}) {
  return React.createElement('label', null, React.createElement('span', null, label), children)
}

export function Input(props: React.InputHTMLAttributes<HTMLInputElement>) {
  return React.createElement('input', props)
}

export function Loading({ label }: { label?: React.ReactNode; className?: string }) {
  return React.createElement('div', { 'data-testid': 'loading' }, label ?? 'loading')
}

export const PageBody = passthrough('PageBody')
export const PageHeader = passthrough('PageHeader')
export const Panel = passthrough('Panel')
export const SearchInput = passthrough('SearchInput')
export const SegmentedControl = passthrough('SegmentedControl')
export const Textarea = passthrough('Textarea')

export function Select({
  value,
  options,
  onChange,
  disabled,
}: {
  value: string | null | undefined
  options: Array<{ value: string; label: React.ReactNode }>
  onChange: (value: string) => void
  disabled?: boolean
}) {
  return React.createElement(
    'select',
    {
      disabled,
      value: value ?? '',
      onChange: (event: { target: { value: string } }) => onChange(event.target.value),
    },
    options.map((option) =>
      React.createElement('option', { key: option.value, value: option.value }, option.label),
    ),
  )
}

export function Switch({
  checked,
  onChange,
  disabled,
}: {
  checked: boolean
  onChange: (checked: boolean) => void
  disabled?: boolean
}) {
  return React.createElement('input', {
    type: 'checkbox',
    disabled,
    checked,
    onChange: (event: { target: { checked: boolean } }) => onChange(event.target.checked),
  })
}

export function SaveBar({
  dirty,
  label = '保存',
  resetLabel = '重置',
  loading,
  disableWhenClean,
  onSave,
  onReset,
}: {
  dirty: boolean
  label?: string
  resetLabel?: string
  statusText?: React.ReactNode
  loading?: boolean
  disableWhenClean?: boolean
  extra?: React.ReactNode
  onSave: () => void
  onReset?: () => void
}) {
  return React.createElement(
    'div',
    { 'data-testid': 'save-bar', 'data-dirty': String(dirty) },
    onReset && dirty
      ? React.createElement('button', { type: 'button', disabled: loading, onClick: onReset }, resetLabel)
      : null,
    React.createElement(
      'button',
      { type: 'button', disabled: loading || (disableWhenClean && !dirty), onClick: onSave },
      label,
    ),
  )
}

export function SettingsSection({
  title,
  description,
  badge,
  actions,
  children,
}: {
  icon?: string
  iconTone?: string
  title: React.ReactNode
  description?: React.ReactNode
  badge?: React.ReactNode
  actions?: React.ReactNode
  noPadding?: boolean
  className?: string
  bodyClassName?: string
  children?: React.ReactNode
}) {
  return React.createElement(
    'section',
    null,
    React.createElement(
      'div',
      null,
      React.createElement('h3', null, title),
      badge,
      description ? React.createElement('p', null, description) : null,
      actions,
    ),
    children,
  )
}

export function SettingSwitch({
  title,
  description,
  checked,
  disabled,
  onChange,
}: {
  title: React.ReactNode
  description?: React.ReactNode
  badge?: React.ReactNode
  checked: boolean
  disabled?: boolean
  compact?: boolean
  className?: string
  onChange: (checked: boolean) => void
}) {
  return React.createElement(
    'label',
    null,
    React.createElement('span', null, title),
    description ? React.createElement('span', null, description) : null,
    React.createElement('input', {
      type: 'checkbox',
      checked,
      disabled,
      onChange: (event: { target: { checked: boolean } }) => onChange(event.target.checked),
    }),
  )
}

export function SecretField({
  label,
  value,
  masked,
  configured,
  disabled,
  clearLabel = '清除',
  onClear,
  onChange,
}: {
  label: string
  value: string
  masked?: string
  configured?: boolean
  required?: boolean
  disabled?: boolean
  hint?: React.ReactNode
  error?: React.ReactNode
  placeholder?: string
  clearLabel?: string
  onClear?: () => void
  onChange: (value: string) => void
  className?: string
}) {
  return React.createElement(
    'div',
    null,
    React.createElement(
      'label',
      null,
      React.createElement('span', null, label),
      React.createElement('input', {
        type: 'password',
        value,
        disabled,
        onChange: (event: { target: { value: string } }) => onChange(event.target.value),
      }),
    ),
    Boolean(masked || configured)
      ? React.createElement('span', { 'data-configured': 'true' }, masked || 'configured')
      : null,
    Boolean(masked || configured) && onClear
      ? React.createElement('button', { type: 'button', disabled, onClick: onClear }, clearLabel)
      : null,
  )
}

export function ConnectionTestBar({
  status,
  title,
  description,
  badge,
  actionLabel,
  loading,
  disabled,
  onTest,
}: {
  status: string
  title: React.ReactNode
  description?: React.ReactNode
  badge?: React.ReactNode
  leading?: React.ReactNode
  actionLabel?: React.ReactNode
  loading?: boolean
  disabled?: boolean
  onTest?: () => void
  extraActions?: React.ReactNode
  className?: string
}) {
  return React.createElement(
    'div',
    { 'data-testid': 'connection-test-bar', 'data-status': status },
    React.createElement('span', null, title),
    badge ? React.createElement('span', null, badge) : null,
    description ? React.createElement('p', null, description) : null,
    onTest
      ? React.createElement(
          'button',
          { type: 'button', disabled: disabled || loading, onClick: onTest },
          actionLabel,
        )
      : null,
  )
}

export function SettingsQueryGuard({
  isLoading,
  isError,
  error,
  errorTitle = '加载失败',
  onRetry,
  children,
}: {
  isLoading: boolean
  isError: boolean
  error?: unknown
  errorTitle?: React.ReactNode
  onRetry?: () => void
  children: React.ReactNode
}) {
  if (isLoading) return React.createElement(Loading)
  if (isError) {
    return React.createElement(
      Alert,
      {
        tone: 'error',
        title: errorTitle,
        action: onRetry
          ? React.createElement('button', { type: 'button', onClick: onRetry }, '重试')
          : undefined,
      },
      errorMessage(error),
    )
  }
  return React.createElement('div', null, children)
}
