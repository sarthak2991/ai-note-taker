export const CHATGPT_CONNECTOR_SETUP_URL = 'https://chatgpt.com/';

export function getClaudeConnectorSetupUrl(mcpUrl: string): string {
  const url = new URL('https://claude.ai/customize/connectors');
  url.searchParams.set('modal', 'add-custom-connector');
  url.searchParams.set('connectorName', 'AI Note Taker');
  url.searchParams.set('connectorUrl', mcpUrl);
  return url.toString();
}
