import { describe, expect, it } from 'vitest';

import { googleOnboardingExtraParams } from '../src/auth/google-oauth-config';
import {
  homeSurfaceChanged,
  pageModalAnimation,
  routeScreenOptions,
  shouldAnimateHomeSurface,
} from '../src/navigation/transitions';

describe('reduced-motion navigation policy', () => {
  it('fades deliberate signed-in and signed-out home changes without hiding the page', () => {
    expect(homeSurfaceChanged('provisioning', 'complete')).toBe(true);
    expect(homeSurfaceChanged('complete', 'idle')).toBe(true);
    expect(homeSurfaceChanged('restoring', 'complete')).toBe(false);
    expect(homeSurfaceChanged('authorizing', 'provisioning')).toBe(false);
    expect(shouldAnimateHomeSurface('provisioning', 'complete', false)).toBe(true);
    expect(shouldAnimateHomeSurface('provisioning', 'complete', true)).toBe(false);
    expect(shouldAnimateHomeSurface('provisioning', 'complete', null)).toBe(false);
  });

  it('applies one reduced-motion-aware transition policy to all route pushes and page modals', () => {
    expect(routeScreenOptions(false)).toEqual({
      animation: 'fade_from_bottom',
      animationDuration: 220,
    });
    expect(routeScreenOptions(true)).toEqual({ animation: 'none', animationDuration: 0 });
    expect(routeScreenOptions(null)).toEqual({ animation: 'none', animationDuration: 0 });
    expect(pageModalAnimation(false)).toBe('slide');
    expect(pageModalAnimation(true)).toBe('none');
    expect(pageModalAnimation(null)).toBe('none');
  });
});

it('keeps offline access and incremental scopes without forcing consent', () => {
  expect(googleOnboardingExtraParams).toEqual({
    access_type: 'offline',
    include_granted_scopes: 'true',
  });
  expect(googleOnboardingExtraParams).not.toHaveProperty('prompt');
});
