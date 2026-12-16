# Editor hints: how to turn them on/off

## 1. AI suggestions (grey "ghost" code, accepted with Tab) — Cursor Tab

Not controlled by a file; toggle it in the UI:

- Status bar (bottom-right) → click **Cursor Tab** → Disable / Snooze / Disable for Python
- or `Ctrl+Shift+J` (Cursor Settings) → **Tab** → toggle **Cursor Tab**

## 2. Editor popups and inline labels

Configured in `.vscode/settings.json` (this project only). Currently all **off**.

| What you see | Setting | Off | On (default) |
|---|---|---|---|
| Grey labels in code (`name:`, `-> int`) | `editor.inlayHints.enabled` | `"off"` | `"on"` |
| Completion list while typing | `editor.quickSuggestions` | `{"other": false, ...}` | `{"other": true, "comments": false, "strings": false}` |
| Completion list after `.` | `editor.suggestOnTriggerCharacters` | `false` | `true` |
| Function signature popup after `(` | `editor.parameterHints.enabled` | `false` | `true` |

To re-enable: change the value, or just delete the line from `.vscode/settings.json`.
Changes apply immediately (if not: `Ctrl+Shift+P` → "Developer: Reload Window").

## 3. On demand, even while disabled

- `Ctrl+Space` — show completion list
- `Ctrl+Shift+Space` — show function signature
- `inlayHints.enabled: "offUnlessPressed"` — show grey labels only while holding `Ctrl+Alt`
