import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Modal, Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, radius, spacing } from './theme';
import {
  notificationForError,
  upsertNotification,
  type AppNotification,
  type NotifyInput,
} from './notification-model';

export { PublicApiError, notificationForError, upsertNotification } from './notification-model';
export type { AppNotification, NotificationSeverity } from './notification-model';

const TOAST_TIMEOUT_MS = 5_000;

type NotificationContextValue = {
  notifications: AppNotification[];
  toast: AppNotification | null;
  notify: (input: NotifyInput) => void;
  reportError: (error: unknown, action: string) => void;
  dismiss: (id: string) => void;
  clear: () => void;
  markRead: () => void;
};

const NotificationContext = createContext<NotificationContextValue | null>(null);

export function NotificationProvider({ children }: { children: ReactNode }) {
  const [notifications, setNotifications] = useState<AppNotification[]>([]);
  const [toast, setToast] = useState<AppNotification | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const notificationsRef = useRef<AppNotification[]>([]);

  const notify = useCallback((input: NotifyInput) => {
    const now = Date.now();
    const next = upsertNotification(notificationsRef.current, input, now);
    const nextToast = next.notification;
    notificationsRef.current = next.notifications;
    setNotifications(notificationsRef.current);
    if (timer.current) clearTimeout(timer.current);
    setToast(nextToast!);
    timer.current = setTimeout(() => setToast(null), TOAST_TIMEOUT_MS);
  }, []);

  const reportError = useCallback((error: unknown, action: string) => {
    notify(notificationForError(error, action));
  }, [notify]);

  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);

  const value = useMemo<NotificationContextValue>(() => ({
    notifications,
    toast,
    notify,
    reportError,
    dismiss: (id) => { notificationsRef.current = notificationsRef.current.filter((item) => item.id !== id); setNotifications(notificationsRef.current); },
    clear: () => {
      notificationsRef.current = [];
      setNotifications([]);
      setToast(null);
      if (timer.current) clearTimeout(timer.current);
      timer.current = null;
    },
    markRead: () => { notificationsRef.current = notificationsRef.current.map((item) => ({ ...item, read: true })); setNotifications(notificationsRef.current); },
  }), [notifications, notify, reportError, toast]);

  return <NotificationContext.Provider value={value}>{children}<Toast notification={toast} /></NotificationContext.Provider>;
}

export function useNotifications(): NotificationContextValue {
  const context = useContext(NotificationContext);
  if (!context) throw new Error('useNotifications must be used inside NotificationProvider.');
  return context;
}

export function NotificationButton() {
  const { notifications, markRead } = useNotifications();
  const [open, setOpen] = useState(false);
  const unread = notifications.filter((item) => !item.read).length;
  const toggle = () => { const next = !open; setOpen(next); if (next) markRead(); };
  return <View style={styles.buttonWrap}>
    <Pressable accessibilityRole="button" accessibilityLabel={`Notifications${unread ? `, ${unread} unread` : ''}`} onPress={toggle} style={styles.button}>
      <Text style={styles.bell}>●</Text><Text style={styles.buttonText}>Notifications</Text>{unread ? <Text style={styles.badge}>{unread}</Text> : null}
    </Pressable>
    <Modal animationType="fade" onRequestClose={() => setOpen(false)} transparent visible={open}>
      <Pressable accessibilityLabel="Close notifications" onPress={() => setOpen(false)} style={styles.modalBackdrop}>
        <View onStartShouldSetResponder={() => true} style={styles.modalPanel}>
          <NotificationPanel onClose={() => setOpen(false)} />
        </View>
      </Pressable>
    </Modal>
  </View>;
}

function NotificationPanel({ onClose }: { onClose: () => void }) {
  const { notifications, clear, dismiss } = useNotifications();
  return <View accessibilityRole="summary" style={styles.panel}>
    <View style={styles.panelHeader}><Text style={styles.panelTitle}>Notifications</Text><Pressable accessibilityRole="button" onPress={onClose}><Text style={styles.link}>Close</Text></Pressable></View>
    {notifications.length ? <><View style={styles.panelActions}><Pressable accessibilityRole="button" onPress={clear}><Text style={styles.link}>Clear all</Text></Pressable></View>{notifications.map((item) => <View key={item.id} style={styles.item}><View style={styles.itemCopy}><Text style={styles.itemTitle}>{item.title}</Text><Text style={styles.itemMessage}>{item.message}</Text><Text style={styles.itemMeta}>{item.action} · {new Date(item.createdAt).toLocaleTimeString()}{item.count > 1 ? ` · Occurred ${item.count} times` : ''}</Text>{item.requestId ? <Text selectable style={styles.itemMeta}>Support reference: {item.requestId}</Text> : null}</View><Pressable accessibilityRole="button" accessibilityLabel={`Dismiss ${item.title}`} onPress={() => dismiss(item.id)}><Text style={styles.link}>Dismiss</Text></Pressable></View>)}</> : <Text style={styles.empty}>You’re all caught up.</Text>}
  </View>;
}

function Toast({ notification }: { notification: AppNotification | null }) {
  if (!notification) return null;
  return <View accessibilityLiveRegion="assertive" accessibilityRole="alert" style={[styles.toast, notification.severity === 'success' && styles.successToast]}><Text style={styles.toastTitle}>{notification.title}</Text><Text style={styles.toastMessage}>{notification.message}</Text></View>;
}

const styles = StyleSheet.create({
  button: { alignItems: 'center', borderColor: colors.line, borderRadius: radius.pill, borderWidth: 1, flexDirection: 'row', gap: 5, paddingHorizontal: 10, paddingVertical: 7 }, bell: { color: colors.coral, fontSize: 13 }, buttonText: { color: colors.ink, fontSize: 11, fontWeight: '800' }, badge: { backgroundColor: colors.coral, borderRadius: 10, color: colors.white, fontSize: 10, fontWeight: '800', minWidth: 18, overflow: 'hidden', paddingHorizontal: 5, textAlign: 'center' },
  panel: { backgroundColor: colors.white, borderColor: colors.line, borderRadius: radius.md, borderWidth: 1, elevation: 8, maxWidth: 380, padding: spacing.sm, width: 330 }, panelHeader: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between' }, panelTitle: { color: colors.ink, fontSize: 16, fontWeight: '800' }, panelActions: { alignItems: 'flex-end', marginTop: spacing.xs }, link: { color: colors.inkMuted, fontSize: 11, fontWeight: '800' }, item: { borderTopColor: colors.line, borderTopWidth: 1, flexDirection: 'row', gap: spacing.sm, marginTop: spacing.sm, paddingTop: spacing.sm }, itemCopy: { flex: 1 }, itemTitle: { color: colors.ink, fontSize: 13, fontWeight: '800' }, itemMessage: { color: colors.inkSoft, fontSize: 12, lineHeight: 17, marginTop: 2 }, itemMeta: { color: colors.inkMuted, fontSize: 10, marginTop: 4 }, empty: { color: colors.inkMuted, fontSize: 12, marginTop: spacing.sm },
  modalBackdrop: { alignItems: 'flex-end', backgroundColor: 'rgba(23, 34, 29, 0.18)', flex: 1, paddingHorizontal: spacing.lg, paddingTop: 72 },
  modalPanel: { maxWidth: 380, width: '100%' },
  buttonWrap: { position: 'relative', zIndex: 40 },
  toast: { backgroundColor: colors.ink, borderRadius: radius.md, maxWidth: 440, padding: spacing.sm, position: 'absolute', right: spacing.lg, top: spacing.lg, zIndex: 50 }, toastTitle: { color: colors.white, fontSize: 13, fontWeight: '800' }, toastMessage: { color: colors.paper, fontSize: 12, lineHeight: 17, marginTop: 2 },
  successToast: { backgroundColor: '#16794D' },
});
