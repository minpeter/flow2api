/* Shared light/dark theme controller for Flow2API pages. */
(() => {
    'use strict';

    const storageKey = 'flow2api.theme';
    const mediaQuery = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;

    const SUN_ICON = '<svg class="h-4 w-4" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg>';
    const MOON_ICON = '<svg class="h-4 w-4" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>';

    function normalize(value) {
        return value === 'dark' || value === 'light' ? value : null;
    }

    function savedTheme() {
        try {
            return normalize(localStorage.getItem(storageKey));
        } catch (_) {
            return null;
        }
    }

    function preferredTheme() {
        const saved = savedTheme();
        if (saved) return saved;
        return mediaQuery && mediaQuery.matches ? 'dark' : 'light';
    }

    let current = preferredTheme();

    function applyTheme(theme) {
        current = theme === 'dark' ? 'dark' : 'light';
        const isDark = current === 'dark';
        document.documentElement.classList.toggle('dark', isDark);
        document.documentElement.dataset.theme = current;
        document.documentElement.style.colorScheme = current;
        updateButtons();
    }

    function labelFor(isDark) {
        const key = isDark ? '切换到亮色模式' : '切换到暗色模式';
        if (window.I18n && typeof window.I18n.t === 'function') {
            return window.I18n.t(key);
        }
        return isDark ? 'Switch to light mode' : 'Switch to dark mode';
    }

    function updateButtons() {
        const isDark = current === 'dark';
        const label = labelFor(isDark);
        document.querySelectorAll('[data-theme-toggle]').forEach(button => {
            button.innerHTML = isDark ? SUN_ICON : MOON_ICON;
            button.setAttribute('title', label);
            button.setAttribute('aria-label', label);
            button.setAttribute('aria-pressed', String(isDark));
        });
    }

    function setTheme(theme, persist = true) {
        const next = normalize(theme);
        if (!next) return;
        const changed = current !== next;
        if (persist) {
            try { localStorage.setItem(storageKey, next); } catch (_) { /* Optional storage. */ }
        }
        applyTheme(next);
        if (changed) window.dispatchEvent(new CustomEvent('themechange', { detail: { theme: current } }));
    }

    function toggle() {
        setTheme(current === 'dark' ? 'light' : 'dark', true);
    }

    // Apply immediately in <head> before body renders to prevent flash of wrong theme.
    applyTheme(current);

    function bind() {
        updateButtons();
        document.addEventListener('click', event => {
            const button = event.target.closest && event.target.closest('[data-theme-toggle]');
            if (button) toggle();
        });
        if (window.I18n && window.I18n.ready && typeof window.I18n.ready.then === 'function') {
            window.I18n.ready.then(updateButtons);
        }
        window.addEventListener('languagechange', updateButtons);
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', bind, { once: true });
    } else {
        bind();
    }

    if (mediaQuery) {
        const onMediaChange = event => {
            if (!savedTheme()) applyTheme(event.matches ? 'dark' : 'light');
        };
        if (typeof mediaQuery.addEventListener === 'function') {
            mediaQuery.addEventListener('change', onMediaChange);
        } else if (typeof mediaQuery.addListener === 'function') {
            mediaQuery.addListener(onMediaChange);
        }
    }

    window.addEventListener('storage', event => {
        if (event.key === storageKey) {
            applyTheme(normalize(event.newValue) || preferredTheme());
        }
    });

    window.Theme = {
        get current() { return current; },
        setTheme,
        toggle,
        sync: updateButtons,
    };
})();
