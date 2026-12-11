export function homeSurfaceChanged(previousState: string, currentState: string): boolean {
  if (previousState === 'restoring') return false;
  return (previousState === 'complete') !== (currentState === 'complete');
}

export function shouldAnimateHomeSurface(
  previousState: string,
  currentState: string,
  reducedMotion: boolean | null,
): boolean {
  return reducedMotion === false && homeSurfaceChanged(previousState, currentState);
}

export function routeScreenOptions(reducedMotion: boolean | null) {
  return reducedMotion === false
    ? { animation: 'fade_from_bottom' as const, animationDuration: 220 }
    : { animation: 'none' as const, animationDuration: 0 };
}

export function pageModalAnimation(reducedMotion: boolean | null): 'slide' | 'none' {
  return reducedMotion === false ? 'slide' : 'none';
}
