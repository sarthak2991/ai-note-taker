import { Stack } from 'expo-router';
import * as WebBrowser from 'expo-web-browser';
import { SafeAreaProvider } from 'react-native-safe-area-context';

import { NotificationProvider } from '../notifications';
import { colors } from '../theme';

WebBrowser.maybeCompleteAuthSession();

export default function RootLayout() {
  return (
    <SafeAreaProvider>
      <NotificationProvider>
        <Stack
          screenOptions={{
            contentStyle: { backgroundColor: colors.paper },
            headerShown: false,
          }}
        >
          <Stack.Screen name="index" />
          <Stack.Screen name="keys" />
          <Stack.Screen name="oauth/google" />
        </Stack>
      </NotificationProvider>
    </SafeAreaProvider>
  );
}
