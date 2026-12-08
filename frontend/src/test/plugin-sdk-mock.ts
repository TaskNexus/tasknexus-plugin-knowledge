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

export const Alert = passthrough('Alert')
export const Badge = passthrough('Badge')
export const Button = passthrough('Button')
export const Card = passthrough('Card')
export const CardGrid = passthrough('CardGrid')
export const Checkbox = passthrough('Checkbox')
export const Dialog = passthrough('Dialog')
export const EmptyState = passthrough('EmptyState')
export const Field = passthrough('Field')
export const Input = passthrough('Input')
export const Loading = passthrough('Loading')
export const PageBody = passthrough('PageBody')
export const PageHeader = passthrough('PageHeader')
export const Panel = passthrough('Panel')
export const SaveBar = passthrough('SaveBar')
export const SearchInput = passthrough('SearchInput')
export const SegmentedControl = passthrough('SegmentedControl')
export const Select = passthrough('Select')
export const Switch = passthrough('Switch')
export const Textarea = passthrough('Textarea')
