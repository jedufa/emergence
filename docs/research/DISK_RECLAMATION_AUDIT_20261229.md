# Root Filesystem Disk Reclamation Forensic Audit (2026-12-29)

This read-only forensic summary explains the increase in free space on the root filesystem from approximately `1.4 GiB` (`1,386,692,608 B`, `1.29 GiB`) at `16:50 CET` to `69 GiB` (`73,964,158,976 B`, `68.88 GiB`) by `17:09 CET` on `2026-12-29`.

- Scope: strictly read-only inspection of user systemd timer journals, temporary cleanup receipts and audit snapshots, Git worktree metadata, and current repository status.
- No secondary storage mount was scanned, and no files were modified or deleted during this audit.
- None of the reclamation passes below were executed by the directive verification swarm; they were standalone host cleanup scripts whose receipts remain in the temporary directory.

---

## 1. Chronological Reclamation Accounting

| Window (CET) | Source receipt / audit | Free before (B) | Free after (B) | Reclaimed (GB) | What changed |
| --- | --- | ---: | ---: | ---: | --- |
| `16:50:22` | `approved-space-cleanup-result.json` | `1,386,692,608` | `35,384,508,416` | `+33.998` | Removed `31,166` files across 8 non-Emergence user/download/build/chain-state directories; wallet checksum and protected-path checks both reported `PASS`. |
| `16:43:04`–`16:51:53` | `root-space-audit.tsv` vs `root-space-second.tsv` | — | `40,898,166,784` (by `16:57:39`) | `+5.514` residual | System log directory dropped `5.356 GB` (systemd journal dropped `3.732 GB`) and snap package store dropped `1.267 GB` (no standalone JSON receipt recorded for those system steps). |
| `16:57:39` | `space-third-direct-result.json` (privileged) | `40,898,166,784` | `~60,107,000,000` (implied) | `+19.209` allocated | Removed 7 non-Emergence build, npm cache, downloaded database, and local tool session/download directories; skipped `0` active targets; preserved backup Git bundle (`100` unverified refs). |
| `16:59:22` | `space-third-worktree-result.json` | — | `67,995,123,712` (by `17:08:19`) | `~7.888` residual | Executed `git worktree remove` (never branch deletion) on clean, non-service-dependent checkouts whose `HEAD` was already retained by a branch or tag. Removed `22` checkouts, then restored `5` dependency checkouts: net `16` clean Emergence checkouts plus `1` unrelated project checkout removed (no per-worktree byte sum recorded in the JSON receipt). |
| `17:08:19`–`17:08:57` | `space-fourth-caches-result.json`, `space-fourth-worktrees-result.json`, `space-fourth-final.json` | `67,995,123,712` | `73,964,158,976` | `+5.969` | Removed inactive Maven/uv caches and superseded daemon releases (active Gradle wrapper dist preserved) and `37` clean unrelated-project checkouts (each pinned under `refs/cleanup/root-space-20261229/*`; `0` Emergence checkouts touched; `12` dirty unrelated-project checkouts preserved). |

Total net change from `16:50:06 CET` to `17:08:57 CET`: **`+72.577 GB` (`+67.593 GiB`)**, matching `df -h` reporting `69G` free (`75%` used) on the root filesystem.

---

## 2. Background Timers Ruled Out

- The user Codex local-state retention timer (`16:29–16:32 CET`) finished with `blocked_count: 843` and `status: "below_floor"` (supported session deletion rejected; no bulk reclamation).
- The user runtime storage release and archive timers (`16:40–17:05 CET`) both reported `released_bytes: 0` and failed with invalid manifest-root pointer errors on every tick in the window.
- An unrelated external CPU process (`pid 3237991`) had exited prior to verification and was not involved in the cleanup receipts above.

---

## 3. Data-Integrity & Non-Loss Verification

- **Primary Emergence checkout:** intact at `fe51c95cc` with all `84` working-tree status entries preserved.
- **Release mirror checkout:** intact at `926192e7c` with its untracked design note preserved.
- **Active directive worktree:** preserved (`local changes` skip rule).
- **Other dirty / service-dependent Emergence checkouts:** all preserved by the cleanup script (`local changes` or `service or process dependency`).
- **Removed clean Emergence checkouts (`16` net after `5` dependency restores):** `16 / 16` have existing retained Git branch refs verified present via `git show-ref`.
- **Unrelated-project backup bundle and dirty worktrees:** backup bundle preserved (`100` missing refs); `12` dirty unrelated-project worktrees preserved; all `37` removed clean unrelated-project checkouts retained under explicit cleanup refs.
- **Secondary storage mount:** untouched and unscanned (`270G` available reported by `df -h`).
- **Temporary filesystem:** `21G` available (`11G` used).
- **Finding:** **PASS — zero unintended removal of research data, Git commits/branches, dirty files, or unrelated user-protected data; root-space reclamation is fully explained by the standalone host cleanup receipts and system log/package compaction.**
