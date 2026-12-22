import { Stack } from 'expo-router';
import * as WebBrowser from 'expo-web-browser';
import { SafeAreaProvider } from 'react-native-safe-area-context';

import { NotificationProvider } from '../notifications';
import { routeScreenOptions } from '../navigation/transitions';
import { useReducedMotion } from '../navigation/use-reduced-motion';
import { colors } from '../theme';

WebBrowser.maybeCompleteAuthSession();

export default function RootLayout() {
  const reducedMotion = useReducedMotion();
  return (
    <SafeAreaProvider>
      <NotificationProvider>
        <Stack
          screenOptions={{
            ...routeScreenOptions(reducedMotion),
            contentStyle: { backgroundColor: colors.paper },
            headerShown: false,
          }}
        >
          <Stack.Screen name="oauth/google" options={{ animation: 'none', animationDuration: 0 }} />
        </Stack>
      </NotificationProvider>
    </SafeAreaProvider>
  );
}
