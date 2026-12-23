import { describe, expect, it } from 'vitest';

import {
  CHATGPT_CONNECTOR_SETUP_URL,
  getClaudeConnectorSetupUrl,
} from '../src/components/mcp-setup';

describe('MCP provider setup links', () => {
  it('prefills Claude connector setup with the canonical endpoint and connector name', () => {
    const setupUrl = new URL(getClaudeConnectorSetupUrl('https://notes.example.test/mcp'));

    expect(setupUrl.origin + setupUrl.pathname).toBe('https://claude.ai/customize/connectors');
    expect(setupUrl.searchParams.get('modal')).toBe('add-custom-connector');
    expect(setupUrl.searchParams.get('connectorName')).toBe('AI Note Taker');
    expect(setupUrl.searchParams.get('connectorUrl')).toBe('https://notes.example.test/mcp');
  });

  it('encodes endpoint characters in the Claude setup link', () => {
    const endpoint = 'https://notes.example.test/mcp?region=us west&mode=read';
    const setupUrl = new URL(getClaudeConnectorSetupUrl(endpoint));

    expect(setupUrl.searchParams.get('connectorUrl')).toBe(endpoint);
  });

  it('links to ChatGPT for manual connector setup', () => {
    expect(CHATGPT_CONNECTOR_SETUP_URL).toBe('https://chatgpt.com/');
  });
});
