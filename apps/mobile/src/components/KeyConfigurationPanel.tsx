import { useEffect, useState } from 'react';
import { ActivityIndicator, Linking, Modal, Pressable, StyleSheet, Text, TextInput, View } from 'react-native';

import {
  deleteLlamaParseCredential,
  deleteProviderCredential,
  getLlamaParseCredentialStatus,
  getProviderCredentialStatus,
  getUserAiPreferences,
  saveLlamaParseCredential,
  saveProviderCredential,
  updateUserAiPreferences,
  type OcrTier,
  type UserAiPreferences,
} from '../api/client';
import { colors, radius, spacing } from '../theme';
import { useNotifications } from '../notifications';

const providers = ['gemini', 'nvidia_nim', 'openrouter'] as const;
type Provider = (typeof providers)[number];
type ProviderStatus = Record<Provider, boolean>;

const emptyProviderStatus: ProviderStatus = {
  gemini: false,
  nvidia_nim: false,
  openrouter: false,
};

type Props = {
  sessionToken: string;
};

type PendingProviderSave = {
  apiKey: string;
  provider: Provider | 'llamaparse';
};

export function KeyConfigurationPanel({ sessionToken }: Props) {
  const { notify, reportError } = useNotifications();
  const [providerKeys, setProviderKeys] = useState<Record<Provider, string>>({
    gemini: '',
    nvidia_nim: '',
    openrouter: '',
  });
  const [visibleProviderKeys, setVisibleProviderKeys] = useState<Record<Provider, boolean>>({
    gemini: false,
    nvidia_nim: false,
    openrouter: false,
  });
  const [configuredProviders, setConfiguredProviders] = useState<ProviderStatus>(emptyProviderStatus);
  const [llamaParseApiKey, setLlamaParseApiKey] = useState('');
  const [visibleLlamaParseKey, setVisibleLlamaParseKey] = useState(false);
  const [hasLlamaParseCredential, setHasLlamaParseCredential] = useState(false);
  const [aiPreferences, setAiPreferences] = useState<UserAiPreferences | null>(null);
  const [savingAiPreferences, setSavingAiPreferences] = useState(false);
  const [pendingProviderSave, setPendingProviderSave] = useState<PendingProviderSave | null>(null);
  const [busy, setBusy] = useState(true);
  const [message, setMessage] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    void Promise.all([
      Promise.all(providers.map(async (provider) => [provider, await getProviderCredentialStatus(sessionToken, provider)] as const)),
      getLlamaParseCredentialStatus(sessionToken),
      getUserAiPreferences(sessionToken),
    ])
      .then(([providerStatuses, llamaParseCredential, nextAiPreferences]) => {
        if (!active) return;
        setConfiguredProviders(Object.fromEntries(
          providerStatuses.map(([provider, status]) => [provider, status.configured]),
        ) as ProviderStatus);
        setHasLlamaParseCredential(llamaParseCredential.configured);
        setAiPreferences(nextAiPreferences);
      })
      .catch((error: unknown) => {
        if (active) reportError(error, 'Load key settings');
      })
      .finally(() => {
        if (active) setBusy(false);
      });
    return () => {
      active = false;
    };
  }, [reportError, sessionToken]);

  const refreshAiPreferences = async () => {
    try {
      setAiPreferences(await getUserAiPreferences(sessionToken));
    } catch (error) {
      reportError(error, 'Refresh AI preferences');
    }
  };

  const refreshProviderStatus = async (provider: Provider) => {
    try {
      const status = await getProviderCredentialStatus(sessionToken, provider);
      setConfiguredProviders((current) => ({ ...current, [provider]: status.configured }));
    } catch (error) {
      reportError(error, 'Refresh provider status');
    }
  };

  const refreshLlamaParseStatus = async () => {
    try {
      const status = await getLlamaParseCredentialStatus(sessionToken);
      setHasLlamaParseCredential(status.configured);
    } catch (error) {
      reportError(error, 'Refresh LlamaParse status');
    }
  };

  const saveProviderKey = (provider: Provider) => {
    const apiKey = providerKeys[provider].trim();
    if (!apiKey) return;
    setPendingProviderSave({ apiKey, provider });
  };

  const removeProviderKey = async (provider: Provider) => {
    setBusy(true);
    try {
      await deleteProviderCredential(sessionToken, provider);
      await refreshProviderStatus(provider);
      setMessage(`${provider} key removed.`);
      notify({ severity: 'success', action: 'Remove provider credential', title: 'Key removed', message: `${provider} key removed securely.` });
      await refreshAiPreferences();
    } catch (error) {
      reportError(error, 'Remove provider credential');
    } finally {
      setBusy(false);
    }
  };

  const savePersonalLlamaParseKey = async () => {
    if (!llamaParseApiKey.trim()) return;
    setPendingProviderSave({ apiKey: llamaParseApiKey.trim(), provider: 'llamaparse' });
  };

  const confirmLlamaParseKeySave = async (apiKey: string) => {
    setBusy(true);
    try {
      await saveLlamaParseCredential(sessionToken, apiKey);
      setLlamaParseApiKey('');
      await refreshLlamaParseStatus();
      setMessage('Personal LlamaParse key saved securely.');
      notify({ severity: 'success', action: 'Save LlamaParse credential', title: 'LlamaParse key saved', message: 'Your personal LlamaParse key is ready for PDF extraction.' });
      await refreshAiPreferences();
    } catch (error) {
      reportError(error, 'Save LlamaParse credential');
    } finally {
      setBusy(false);
    }
  };

  const confirmProviderKeySave = async () => {
    if (!pendingProviderSave) return;
    const { apiKey, provider } = pendingProviderSave;
    setPendingProviderSave(null);
    if (provider === 'llamaparse') {
      await confirmLlamaParseKeySave(apiKey);
      return;
    }
    setBusy(true);
    try {
      await saveProviderCredential(sessionToken, provider, apiKey);
      setProviderKeys((current) => ({ ...current, [provider]: '' }));
      await refreshProviderStatus(provider);
      setMessage(`${provider} key saved as encrypted credential.`);
      notify({ severity: 'success', action: 'Save provider credential', title: 'Key saved', message: `${provider} key saved securely.` });
      await refreshAiPreferences();
    } catch (error) {
      reportError(error, 'Save provider credential');
    } finally {
      setBusy(false);
    }
  };

  const removePersonalLlamaParseKey = async () => {
    setBusy(true);
    try {
      await deleteLlamaParseCredential(sessionToken);
      await refreshLlamaParseStatus();
      setMessage('Personal LlamaParse key removed.');
      notify({ severity: 'success', action: 'Remove LlamaParse credential', title: 'LlamaParse key removed', message: 'Your personal LlamaParse key was removed.' });
      await refreshAiPreferences();
    } catch (error) {
      reportError(error, 'Remove LlamaParse credential');
    } finally {
      setBusy(false);
    }
  };

  const saveAiPreferences = async (
    next: UserAiPreferences['llm']['enabled_models'],
    tier: OcrTier,
    successMessage = 'AI preferences saved.',
  ) => {
    if (!aiPreferences) return;
    setSavingAiPreferences(true);
    try {
      const saved = await updateUserAiPreferences(sessionToken, {
        schema_version: aiPreferences.schema_version,
        revision: aiPreferences.revision,
        llm: { enabled_models: next },
        ocr: { tier },
      });
      setAiPreferences(saved);
      setMessage(successMessage);
      notify({ severity: 'success', action: 'Save AI preferences', title: 'AI preferences saved', message: successMessage });
    } catch (error) {
      reportError(error, 'Save AI preferences');
    } finally {
      setSavingAiPreferences(false);
    }
  };

  const toggleAiModel = (provider: string, model: string) => {
    if (!aiPreferences || savingAiPreferences) return;
    const current = aiPreferences.llm.enabled_models[provider];
    const enabled = current === undefined || current.includes(model);
    const nextModels = { ...aiPreferences.llm.enabled_models };
    const providerModels = current ?? aiPreferences.available_models
      .filter((item) => item.provider === provider)
      .map((item) => item.model);
    nextModels[provider] = enabled
      ? providerModels.filter((item) => item !== model)
      : [...providerModels, model];
    void saveAiPreferences(
      nextModels,
      aiPreferences.ocr.tier,
      `${provider} ${model} ${enabled ? 'disabled' : 'enabled'}.`,
    );
  };

  const visibleModels = aiPreferences?.available_models.filter(
    (item) => item.provider !== 'groq' && item.configured,
  ) ?? [];

  return (
    <View style={styles.panel}>
      <View style={styles.headingRow}>
        <View>
          <Text style={styles.kicker}>SECURE CREDENTIALS</Text>
          <Text style={styles.heading}>Configure keys</Text>
        </View>
        {busy ? <ActivityIndicator color={colors.ink} /> : null}
      </View>
      <Text style={styles.helper}>
        Keys are encrypted before storage and are never returned to the app after saving.
      </Text>
      {message ? <Text style={styles.message}>{message}</Text> : null}

      <Modal
        animationType="fade"
        onRequestClose={() => setPendingProviderSave(null)}
        transparent
        visible={pendingProviderSave !== null}
      >
        <View style={styles.modalBackdrop}>
          <View style={styles.confirmationCard}>
            <Text style={styles.confirmationTitle}>Encrypt and save key?</Text>
            <Text style={styles.helper}>
              Your {pendingProviderSave?.provider === 'llamaparse' ? 'LlamaParse' : pendingProviderSave?.provider ?? 'provider'} key will be encrypted before storage and cannot be displayed again.
            </Text>
            <View style={styles.toolbar}>
              <SmallButton label="Cancel" onPress={() => setPendingProviderSave(null)} secondary />
              <SmallButton label="Save encrypted key" onPress={() => void confirmProviderKeySave()} />
            </View>
          </View>
        </View>
      </Modal>

      <View style={styles.keyGroup}>
        <Text style={styles.subheading}>LlamaParse</Text>
        <ConsoleLink label="Get a LlamaParse API key" url="https://cloud.llamaindex.ai/api-key" />
        <Text style={styles.helper}>
          {hasLlamaParseCredential
            ? 'A personal LlamaParse key is active for PDF extraction.'
            : 'Add your personal LlamaParse key to extract PDFs.'}
        </Text>
        <KeyInputRow
          accessibilityLabel="Personal LlamaParse API key"
          disabled={hasLlamaParseCredential}
          onChangeText={setLlamaParseApiKey}
          onRemove={hasLlamaParseCredential ? () => void removePersonalLlamaParseKey() : undefined}
          onSave={() => void savePersonalLlamaParseKey()}
          onToggleVisibility={() => setVisibleLlamaParseKey((visible) => !visible)}
          placeholder="Personal LlamaParse API key"
          saveLabel="Save key"
          secureTextEntry={!visibleLlamaParseKey}
          value={llamaParseApiKey}
        />
      </View>

      <View style={styles.keyGroup}>
        <Text style={styles.subheading}>AI providers</Text>
        <Text style={styles.helper}>
          Add one or more provider keys. The assistant selects the best available provider and falls back when needed.
        </Text>
        {providers.map((provider) => (
          <View key={provider} style={styles.providerGroup}>
            <ConsoleLink label={`Get ${provider === 'nvidia_nim' ? 'NVIDIA NIM' : provider} API key`} url={{ gemini: 'https://aistudio.google.com/app/apikey', nvidia_nim: 'https://build.nvidia.com/settings/api-keys', openrouter: 'https://openrouter.ai/settings/keys' }[provider]} />
            <Text style={styles.helper}>
              {provider}: {configuredProviders[provider] ? 'encrypted credential configured' : 'no credential configured'}
            </Text>
            <KeyInputRow
              accessibilityLabel={`${provider} API key`}
              disabled={configuredProviders[provider]}
              onChangeText={(value) => setProviderKeys((current) => ({ ...current, [provider]: value }))}
              onRemove={configuredProviders[provider] ? () => void removeProviderKey(provider) : undefined}
              onSave={() => saveProviderKey(provider)}
              onToggleVisibility={() => setVisibleProviderKeys((current) => ({ ...current, [provider]: !current[provider] }))}
              placeholder={`${provider} API key`}
              saveLabel="Save key"
              secureTextEntry={!visibleProviderKeys[provider]}
              value={providerKeys[provider]}
            />
          </View>
        ))}
      </View>

      {aiPreferences ? (
        <View style={styles.keyGroup}>
          <Text style={styles.subheading}>AI preferences</Text>
          <Text style={styles.helper}>
            Enable only models with a configured personal credential. The server still enforces capability and quota rules.
          </Text>
          {visibleModels.map((item) => {
            const providerSelection = aiPreferences.llm.enabled_models[item.provider];
            const enabled = providerSelection === undefined || providerSelection.includes(item.model);
            return (
              <Pressable
                accessibilityLabel={`${enabled ? 'Disable' : 'Enable'} ${item.provider} ${item.model}`}
                disabled={savingAiPreferences || !item.configured}
                key={`${item.provider}:${item.model}`}
                onPress={() => toggleAiModel(item.provider, item.model)}
                style={[styles.preferenceRow, !item.configured ? styles.disabledRow : null]}
              >
                <View style={styles.preferenceCopy}>
                  <Text style={styles.preferenceName}>{item.provider}: {item.model}</Text>
                  <Text style={styles.preferenceMeta}>
                    {!item.configured ? 'Credential required' : enabled ? 'Enabled for assistant calls' : 'Disabled by you'}
                  </Text>
                </View>
                <Text style={styles.preferenceMeta}>{enabled ? 'ON' : 'OFF'}</Text>
              </Pressable>
            );
          })}
          <Text style={styles.helper}>OCR tier (default: Fast). Higher tiers use more LlamaParse credits per page.</Text>
          <View style={styles.toolbar}>
            {([
              ['fast', 'Fast · 1 credit/page'],
              ['cost_effective', 'Cost-effective · 3 credits/page'],
              ['agentic', 'Agentic · 10 credits/page'],
              ['agentic_plus', 'Agentic Plus · 25 credits/page'],
            ] as const).map(([tier, label]) => (
              <SmallButton
                key={tier}
                label={label}
                onPress={() => void saveAiPreferences(aiPreferences.llm.enabled_models, tier)}
                secondary={aiPreferences.ocr.tier !== tier || !hasLlamaParseCredential}
                disabled={!hasLlamaParseCredential || savingAiPreferences}
              />
            ))}
          </View>
        </View>
      ) : null}
    </View>
  );
}

function ConsoleLink({ label, url }: { label: string; url: string }) {
  const { reportError } = useNotifications();
  return <Pressable accessibilityRole="link" onPress={() => void Linking.openURL(url).catch((error: unknown) => reportError(error, 'Open provider key console'))}><Text style={styles.consoleLink}>{label} ↗</Text></Pressable>;
}

function KeyInputRow({
  accessibilityLabel,
  disabled = false,
  onChangeText,
  onRemove,
  onSave,
  onToggleVisibility,
  placeholder,
  saveLabel,
  secureTextEntry,
  value,
}: {
  accessibilityLabel: string;
  disabled?: boolean;
  onChangeText: (value: string) => void;
  onRemove?: () => void;
  onSave: () => void;
  onToggleVisibility: () => void;
  placeholder: string;
  saveLabel: string;
  secureTextEntry: boolean;
  value: string;
}) {
  return (
    <View style={styles.keyInputRow}>
      <TextInput
        accessibilityLabel={accessibilityLabel}
        autoCapitalize="none"
        autoCorrect={false}
        editable={!disabled}
        onChangeText={onChangeText}
        placeholder={placeholder}
        secureTextEntry={secureTextEntry}
        style={[styles.input, styles.keyInput, disabled && styles.disabledInput]}
        value={value}
      />
      <Pressable
        accessibilityLabel={`${secureTextEntry ? 'Show' : 'Hide'} ${accessibilityLabel}`}
        accessibilityRole="button"
        accessibilityState={{ selected: !secureTextEntry }}
        onPress={onToggleVisibility}
        style={styles.visibilityButton}
      >
        <Text style={styles.visibilityIcon}>👁</Text>
      </Pressable>
      {onRemove ? <SmallButton label="Remove key" onPress={onRemove} secondary /> : null}
      <SmallButton disabled={disabled} label={saveLabel} onPress={onSave} secondary />
    </View>
  );
}

function SmallButton({
  disabled = false,
  label,
  onPress,
  secondary = false,
}: {
  disabled?: boolean;
  label: string;
  onPress: () => void;
  secondary?: boolean;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      disabled={disabled}
      onPress={onPress}
      style={[styles.smallButton, secondary && styles.secondaryButton, disabled && styles.disabledButton]}
    >
      <Text style={[styles.smallButtonLabel, secondary && styles.secondaryButtonLabel]}>{label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  panel: { gap: spacing.md },
  headingRow: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between' },
  kicker: { color: colors.coral, fontSize: 10, fontWeight: '900', letterSpacing: 1.5 },
  heading: { color: colors.ink, fontSize: 28, fontWeight: '800', marginTop: spacing.xs },
  subheading: { color: colors.ink, fontSize: 18, fontWeight: '800' },
  helper: { color: colors.inkSoft, fontSize: 12, lineHeight: 18 },
  message: { color: colors.inkSoft, fontSize: 13 },
  toolbar: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm },
  keyGroup: { gap: spacing.sm },
  providerGroup: { gap: spacing.xs },
  keyInputRow: { alignItems: 'center', flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm },
  input: {
    backgroundColor: colors.paper,
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    color: colors.ink,
    fontSize: 14,
    paddingHorizontal: 14,
    paddingVertical: 12,
  },
  keyInput: { flex: 1, minWidth: 220 },
  visibilityButton: { alignItems: 'center', borderColor: colors.line, borderRadius: radius.md, borderWidth: 1, justifyContent: 'center', minHeight: 46, paddingHorizontal: 12 },
  visibilityIcon: { fontSize: 18 },
  disabledInput: { backgroundColor: colors.line, color: colors.inkSoft },
  modalBackdrop: {
    alignItems: 'center',
    backgroundColor: 'rgba(16, 24, 40, 0.55)',
    flex: 1,
    justifyContent: 'center',
    padding: spacing.lg,
  },
  confirmationCard: {
    backgroundColor: colors.white,
    borderRadius: radius.lg,
    gap: spacing.md,
    maxWidth: 420,
    padding: spacing.lg,
    width: '100%',
  },
  confirmationTitle: { color: colors.ink, fontSize: 18, fontWeight: '800' },
  disabledRow: { opacity: 0.55 },
  preferenceRow: {
    alignItems: 'center',
    backgroundColor: colors.white,
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    flexDirection: 'row',
    padding: spacing.md,
  },
  preferenceCopy: { flex: 1 },
  preferenceName: { color: colors.ink, fontSize: 16, fontWeight: '800' },
  preferenceMeta: { color: colors.inkSoft, fontSize: 11, marginTop: 3 },
  consoleLink: { color: colors.coral, fontSize: 13, fontWeight: '700' },
  smallButton: {
    backgroundColor: colors.ink,
    borderRadius: radius.md,
    paddingHorizontal: 16,
    paddingVertical: 11,
  },
  secondaryButton: { backgroundColor: colors.white, borderColor: colors.line, borderWidth: 1 },
  disabledButton: { opacity: 0.45 },
  smallButtonLabel: { color: colors.white, fontSize: 12, fontWeight: '800' },
  secondaryButtonLabel: { color: colors.ink },
});
