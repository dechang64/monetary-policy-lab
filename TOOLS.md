
## 2026-12-07 git push 对账坑
`git push <完整URL>` 成功后本地 `origin/main` tracking ref **不自动刷新**——`git rev-parse origin/main` 显示旧值会造成"没推上去"的假象。对账用 `git ls-remote <url> main` 或先 `git fetch origin`。
