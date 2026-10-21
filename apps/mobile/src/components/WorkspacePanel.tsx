import * as DocumentPicker from 'expo-document-picker';
import { useCallback, useEffect, useState } from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, TextInput, View } from 'react-native';

import {
  createGlobalRule,
  createNote,
  createTag,
  createTopic,
  getNote,
  listNotes,
  listRules,
  listTags,
  listTopics,
  setNoteTrashed,
  synchronizeNotes,
  updateNote,
  uploadFile,
  type Note,
  type Rule,
  type Tag,
  type Topic,
} from '../api/client';
import { colors, radius, spacing } from '../theme';

type Props = { sessionToken: string };

export function WorkspacePanel({ sessionToken }: Props) {
  const [notes, setNotes] = useState<Note[]>([]);
  const [topics, setTopics] = useState<Topic[]>([]);
  const [tags, setTags] = useState<Tag[]>([]);
  const [rules, setRules] = useState<Rule[]>([]);
  const [selected, setSelected] = useState<Note | null>(null);
  const [name, setName] = useState('');
  const [content, setContent] = useState('');
  const [newTopic, setNewTopic] = useState('');
  const [newTag, setNewTag] = useState('');
  const [newRule, setNewRule] = useState('');
  const [showTrash, setShowTrash] = useState(false);
  const [busy, setBusy] = useState(true);
  const [message, setMessage] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    await Promise.resolve();
    setBusy(true);
    try {
      const [nextNotes, nextTopics, nextTags, nextRules] = await Promise.all([
        listNotes(sessionToken, showTrash),
        listTopics(sessionToken),
        listTags(sessionToken),
        listRules(sessionToken),
      ]);
      setNotes(nextNotes);
      setTopics(nextTopics);
      setTags(nextTags);
      setRules(nextRules);
      setMessage(null);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Workspace could not be loaded.');
    } finally {
      setBusy(false);
    }
  }, [sessionToken, showTrash]);

  useEffect(() => {
    let active = true;
    void Promise.all([
      listNotes(sessionToken, showTrash),
      listTopics(sessionToken),
      listTags(sessionToken),
      listRules(sessionToken),
    ])
      .then(([nextNotes, nextTopics, nextTags, nextRules]) => {
        if (!active) return;
        setNotes(nextNotes);
        setTopics(nextTopics);
        setTags(nextTags);
        setRules(nextRules);
        setMessage(null);
      })
      .catch((error: unknown) => {
        if (active) {
          setMessage(error instanceof Error ? error.message : 'Workspace could not be loaded.');
        }
      })
      .finally(() => {
        if (active) setBusy(false);
      });
    return () => {
      active = false;
    };
  }, [sessionToken, showTrash]);

  const openNote = async (note: Note) => {
    setBusy(true);
    try {
      const loaded = await getNote(sessionToken, note.id);
      setSelected(loaded);
      setName(loaded.name);
      setContent(loaded.content ?? '');
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Note could not be opened.');
    } finally {
      setBusy(false);
    }
  };

  const addNote = async () => {
    setBusy(true);
    try {
      const note = await createNote(sessionToken, { name: 'Untitled.md', content: '' });
      setSelected(note);
      setName(note.name);
      setContent('');
      await refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Note could not be created.');
      setBusy(false);
    }
  };

  const saveNote = async () => {
    if (!selected) return;
    setBusy(true);
    try {
      const note = await updateNote(sessionToken, selected.id, { name, content });
      setSelected({ ...note, content });
      setMessage('Saved to Google Drive.');
      await refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Note could not be saved.');
      setBusy(false);
    }
  };

  const toggleTrash = async (note: Note) => {
    setBusy(true);
    try {
      await setNoteTrashed(sessionToken, note.id, !note.trashed);
      if (selected?.id === note.id) setSelected(null);
      await refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Trash state could not be changed.');
      setBusy(false);
    }
  };

  const sync = async () => {
    setBusy(true);
    try {
      const result = await synchronizeNotes(sessionToken);
      setMessage(`Sync found ${result.items_seen} items and added ${result.notes_added} notes.`);
      await refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Drive sync failed.');
      setBusy(false);
    }
  };

  const upload = async () => {
    const result = await DocumentPicker.getDocumentAsync({ copyToCacheDirectory: true });
    if (result.canceled) return;
    setBusy(true);
    try {
      const asset = result.assets[0];
      const response = await fetch(asset.uri);
      await uploadFile(sessionToken, {
        name: asset.name,
        mimeType: asset.mimeType ?? 'application/octet-stream',
        content: await response.arrayBuffer(),
      });
      setMessage(`${asset.name} uploaded to Google Drive.`);
      await sync();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'File upload failed.');
      setBusy(false);
    }
  };

  const addOrganizationItem = async (kind: 'topic' | 'tag' | 'rule') => {
    const value = kind === 'topic' ? newTopic : kind === 'tag' ? newTag : newRule;
    if (!value.trim()) return;
    setBusy(true);
    try {
      if (kind === 'topic') {
        await createTopic(sessionToken, value);
        setNewTopic('');
      } else if (kind === 'tag') {
        await createTag(sessionToken, value);
        setNewTag('');
      } else {
        await createGlobalRule(sessionToken, value);
        setNewRule('');
      }
      await refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : `${kind} could not be created.`);
      setBusy(false);
    }
  };

  return (
    <View style={styles.panel}>
      <View style={styles.headingRow}>
        <View>
          <Text style={styles.kicker}>YOUR LIBRARY</Text>
          <Text style={styles.heading}>Notes and organization</Text>
        </View>
        {busy ? <ActivityIndicator color={colors.ink} /> : null}
      </View>
      <View style={styles.toolbar}>
        <SmallButton label="New note" onPress={addNote} />
        <SmallButton label="Upload file" onPress={() => void upload()} secondary />
        <SmallButton label="Sync Drive" onPress={sync} secondary />
        <SmallButton
          label={showTrash ? 'Hide trash' : 'Show trash'}
          onPress={() => setShowTrash((value) => !value)}
          secondary
        />
      </View>
      {message ? <Text style={styles.message}>{message}</Text> : null}

      <View style={styles.noteList}>
        {notes.length === 0 && !busy ? <Text style={styles.empty}>No notes yet.</Text> : null}
        {notes.map((note) => (
          <Pressable key={note.id} onPress={() => void openNote(note)} style={styles.noteRow}>
            <View style={styles.noteCopy}>
              <Text style={styles.noteName}>{note.name}</Text>
              <Text style={styles.noteMeta}>{note.trashed ? 'In trash' : 'Google Drive'}</Text>
            </View>
            <Pressable onPress={() => void toggleTrash(note)} style={styles.textButton}>
              <Text style={styles.textButtonLabel}>{note.trashed ? 'Restore' : 'Trash'}</Text>
            </Pressable>
          </Pressable>
        ))}
      </View>

      {selected ? (
        <View style={styles.editor}>
          <Text style={styles.subheading}>Edit note</Text>
          <TextInput
            accessibilityLabel="Note name"
            onChangeText={setName}
            placeholder="Note name"
            style={styles.input}
            value={name}
          />
          <TextInput
            accessibilityLabel="Note content"
            multiline
            onChangeText={setContent}
            placeholder="Start writing…"
            style={[styles.input, styles.bodyInput]}
            textAlignVertical="top"
            value={content}
          />
          <SmallButton label="Save to Drive" onPress={saveNote} />
        </View>
      ) : null}

      <View style={styles.organization}>
        <Text style={styles.subheading}>Organization</Text>
        <Composer
          label="Topic"
          value={newTopic}
          onChange={setNewTopic}
          onAdd={() => void addOrganizationItem('topic')}
        />
        <Text style={styles.chips}>{topics.map((value) => value.name).join('  ·  ') || 'No topics'}</Text>
        <Composer
          label="Tag"
          value={newTag}
          onChange={setNewTag}
          onAdd={() => void addOrganizationItem('tag')}
        />
        <Text style={styles.chips}>{tags.map((value) => `#${value.name}`).join('  ') || 'No tags'}</Text>
        <Composer
          label="Global rule"
          value={newRule}
          onChange={setNewRule}
          onAdd={() => void addOrganizationItem('rule')}
        />
        <Text style={styles.chips}>
          {rules.map((value) => value.instruction).join('  ·  ') || 'No rules'}
        </Text>
      </View>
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

function Composer({
  label,
  value,
  onChange,
  onAdd,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  onAdd: () => void;
}) {
  return (
    <View style={styles.composer}>
      <TextInput
        accessibilityLabel={`New ${label}`}
        onChangeText={onChange}
        placeholder={`New ${label.toLowerCase()}`}
        style={[styles.input, styles.composerInput]}
        value={value}
      />
      <SmallButton label={`Add ${label}`} onPress={onAdd} secondary />
    </View>
  );
}

const styles = StyleSheet.create({
  panel: { gap: spacing.md },
  headingRow: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between' },
  kicker: { color: colors.coral, fontSize: 10, fontWeight: '900', letterSpacing: 1.5 },
  heading: { color: colors.ink, fontSize: 28, fontWeight: '800', marginTop: spacing.xs },
  subheading: { color: colors.ink, fontSize: 18, fontWeight: '800' },
  toolbar: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm },
  smallButton: {
    backgroundColor: colors.ink,
    borderRadius: radius.md,
    paddingHorizontal: 16,
    paddingVertical: 11,
  },
  secondaryButton: { backgroundColor: colors.white, borderColor: colors.line, borderWidth: 1 },
  smallButtonLabel: { color: colors.white, fontSize: 12, fontWeight: '800' },
  secondaryButtonLabel: { color: colors.ink },
  message: { color: colors.inkSoft, fontSize: 13 },
  noteList: { gap: spacing.sm },
  noteRow: {
    alignItems: 'center',
    backgroundColor: colors.white,
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    flexDirection: 'row',
    padding: spacing.md,
  },
  noteCopy: { flex: 1 },
  noteName: { color: colors.ink, fontSize: 16, fontWeight: '800' },
  noteMeta: { color: colors.inkSoft, fontSize: 11, marginTop: 3 },
  textButton: { padding: spacing.sm },
  textButtonLabel: { color: colors.coral, fontSize: 12, fontWeight: '800' },
  empty: { color: colors.inkSoft, fontSize: 14 },
  editor: { backgroundColor: colors.white, borderRadius: radius.lg, gap: spacing.sm, padding: spacing.md },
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
  bodyInput: { minHeight: 180 },
  organization: { borderTopColor: colors.line, borderTopWidth: 1, gap: spacing.sm, paddingTop: spacing.lg },
  composer: { alignItems: 'center', flexDirection: 'row', gap: spacing.sm },
  composerInput: { flex: 1 },
  chips: { color: colors.inkSoft, fontSize: 13, lineHeight: 20 },
});
