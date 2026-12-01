import { useEffect, useState } from 'react';
import { ActivityIndicator, Alert, Pressable, StyleSheet, Text, TextInput, View } from 'react-native';

import {
  deleteLlamaParseCredential,
  deleteProviderCredential,
  getLlamaParseCredentialStatus,
  getProviderCredentialStatus,
  saveLlamaParseCredential,
  saveProviderCredential,
} from '../api/client';
import { colors, radius, spacing } from '../theme';
import { useNotifications } from '../notifications';

const providers = ['groq', 'gemini', 'nvidia_nim', 'openrouter'] as const;
type Provider = (typeof providers)[number];
type ProviderStatus = Record<Provider, boolean>;

const emptyProviderStatus: ProviderStatus = {
  groq: false,
  gemini: false,
  nvidia_nim: false,
  openrouter: false,
};

type Props = {
  sessionToken: string;
};

export function KeyConfigurationPanel({ sessionToken }: Props) {
  const { reportError } = useNotifications();
  const [providerKeys, setProviderKeys] = useState<Record<Provider, string>>({
    groq: '',
    gemini: '',
    nvidia_nim: '',
    openrouter: '',
  });
  const [configuredProviders, setConfiguredProviders] = useState<ProviderStatus>(emptyProviderStatus);
  const [llamaParseApiKey, setLlamaParseApiKey] = useState('');
  const [hasLlamaParseCredential, setHasLlamaParseCredential] = useState(false);
  const [busy, setBusy] = useState(true);
  const [message, setMessage] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    void Promise.all([
      Promise.all(providers.map(async (provider) => [provider, await getProviderCredentialStatus(sessionToken, provider)] as const)),
      getLlamaParseCredentialStatus(sessionToken),
    ])
      .then(([providerStatuses, llamaParseCredential]) => {
        if (!active) return;
        setConfiguredProviders(Object.fromEntries(
          providerStatuses.map(([provider, status]) => [provider, status.configured]),
        ) as ProviderStatus);
        setHasLlamaParseCredential(llamaParseCredential.configured);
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

  const saveProviderKey = (provider: Provider) => {
    const apiKey = providerKeys[provider].trim();
    if (!apiKey) return;
    Alert.alert(
      'Encrypt and save key?',
      `Your ${provider} key will be encrypted before storage and cannot be displayed again.`,
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Save encrypted key',
          onPress: () => void (async () => {
            setBusy(true);
            try {
              await saveProviderCredential(sessionToken, provider, apiKey);
              setProviderKeys((current) => ({ ...current, [provider]: '' }));
              setConfiguredProviders((current) => ({ ...current, [provider]: true }));
              setMessage(`${provider} key saved as encrypted credential.`);
            } catch (error) {
              reportError(error, 'Save provider credential');
            } finally {
              setBusy(false);
            }
          })(),
        },
      ],
    );
  };

  const removeProviderKey = async (provider: Provider) => {
    setBusy(true);
    try {
      await deleteProviderCredential(sessionToken, provider);
      setConfiguredProviders((current) => ({ ...current, [provider]: false }));
      setMessage(`${provider} key removed.`);
    } catch (error) {
      reportError(error, 'Remove provider credential');
    } finally {
      setBusy(false);
    }
  };

  const savePersonalLlamaParseKey = async () => {
    if (!llamaParseApiKey.trim()) return;
    setBusy(true);
    try {
      await saveLlamaParseCredential(sessionToken, llamaParseApiKey.trim());
      setLlamaParseApiKey('');
      setHasLlamaParseCredential(true);
      setMessage('Personal LlamaParse key saved securely.');
    } catch (error) {
      reportError(error, 'Save LlamaParse credential');
    } finally {
      setBusy(false);
    }
  };

  const removePersonalLlamaParseKey = async () => {
    setBusy(true);
    try {
      await deleteLlamaParseCredential(sessionToken);
      setHasLlamaParseCredential(false);
      setMessage('Personal LlamaParse key removed.');
    } catch (error) {
      reportError(error, 'Remove LlamaParse credential');
    } finally {
      setBusy(false);
    }
  };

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

      <View style={styles.keyGroup}>
        <Text style={styles.subheading}>LlamaParse</Text>
        <Text style={styles.helper}>
          {hasLlamaParseCredential
            ? 'A personal LlamaParse key is active for PDF extraction.'
            : 'Add your personal LlamaParse key to extract PDFs.'}
        </Text>
        <KeyInputRow
          accessibilityLabel="Personal LlamaParse API key"
          onChangeText={setLlamaParseApiKey}
          onSave={() => void savePersonalLlamaParseKey()}
          placeholder="Personal LlamaParse API key"
          saveLabel="Save key"
          value={llamaParseApiKey}
        />
        {hasLlamaParseCredential ? (
          <SmallButton label="Remove key" onPress={() => void removePersonalLlamaParseKey()} secondary />
        ) : null}
      </View>

      <View style={styles.keyGroup}>
        <Text style={styles.subheading}>AI providers</Text>
        <Text style={styles.helper}>
          Add one or more provider keys. The assistant selects the best available provider and falls back when needed.
        </Text>
        {providers.map((provider) => (
          <View key={provider} style={styles.providerGroup}>
            <Text style={styles.helper}>
              {provider}: {configuredProviders[provider] ? 'encrypted credential configured' : 'no credential configured'}
            </Text>
            <KeyInputRow
              accessibilityLabel={`${provider} API key`}
              onChangeText={(value) => setProviderKeys((current) => ({ ...current, [provider]: value }))}
              onSave={() => saveProviderKey(provider)}
              placeholder={`${provider} API key`}
              saveLabel="Save key"
              value={providerKeys[provider]}
            />
            {configuredProviders[provider] ? (
              <SmallButton label="Remove key" onPress={() => void removeProviderKey(provider)} secondary />
            ) : null}
          </View>
        ))}
      </View>
    </View>
  );
}

function KeyInputRow({
  accessibilityLabel,
  onChangeText,
  onSave,
  placeholder,
  saveLabel,
  value,
}: {
  accessibilityLabel: string;
  onChangeText: (value: string) => void;
  onSave: () => void;
  placeholder: string;
  saveLabel: string;
  value: string;
}) {
  return (
    <View style={styles.keyInputRow}>
      <TextInput
        accessibilityLabel={accessibilityLabel}
        autoCapitalize="none"
        autoCorrect={false}
        onChangeText={onChangeText}
        placeholder={placeholder}
        secureTextEntry
        style={[styles.input, styles.keyInput]}
        value={value}
      />
      <SmallButton label={saveLabel} onPress={onSave} secondary />
    </View>
  );
}

function SmallButton({
  label,
  onPress,
  secondary = false,
}: {
  label: string;
  onPress: () => void;
  secondary?: boolean;
}) {
  return (
    <Pressable onPress={onPress} style={[styles.smallButton, secondary && styles.secondaryButton]}>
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
  smallButton: {
    backgroundColor: colors.ink,
    borderRadius: radius.md,
    paddingHorizontal: 16,
    paddingVertical: 11,
  },
  secondaryButton: { backgroundColor: colors.white, borderColor: colors.line, borderWidth: 1 },
  smallButtonLabel: { color: colors.white, fontSize: 12, fontWeight: '800' },
  secondaryButtonLabel: { color: colors.ink },
});
