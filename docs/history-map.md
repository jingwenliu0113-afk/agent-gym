# Commit 編號對照（2026-11-29 倉庫整理）

2026-11-29 公開整理倉庫時改寫了 Git 歷史，移除了僅供本機使用的工作檔與提交尾註。所有 commit 的時間都沒有改變，
但 commit 編號因此改變。本檔列出舊文件引用的舊編號所對應的新 commit。

- 其他變動：2026-11-28 的 commit（舊 `f2a20c4` → 新 `c7c01e5`）改寫了標題，作者、時間與檔案內容都沒有改變。
- 驗證：舊歷史共 92 個 commit。以 author 時間、committer 時間加標題配對 78 組 commit，沒有重複配對；標題改寫的那 1 組以兩個時間
  與檔案內容配對，新歷史的 79 個 commit 因此都有對應的舊 commit。除上述變動外，作者與 committer 都相同，檔案內容逐位元相同。
- 沒有對應新 commit 的 13 個 commit，只改了被移除的工作檔。
- 凍結紀錄（`034-freeze-record.json`、`036-freeze-record.json`）維持原樣，其中的 `code_commit` 是舊編號，對應的新 commit 見下表。

| 舊 | 新 | 標題 | 引用處 |
| --- | --- | --- | --- |
| `7992c2e` | `2a017c2` | feat: run agent-gym's own Ollama server inside the GPU lock, sharing the model files read-only (decision 029) | [decision 031](decisions/031-own-server-review-fixes.md) |
| `3e12dd6` | `64dc011` | feat: seal the round-1 results (docs/results, README block, raw run directories) with sha256 (decision 034 §1) | [decision 034](decisions/034-study2-proposal.md)（2 處） |
| `4153721` | `bac292e` | fix: validation B for Study 2 — wording, rule attribution, stronger A checks, separate RNG streams, function-level locks (decision 034) | decision 034 |
| `a13f300` | `10aa730` | feat: Study 2 freeze-record tool and drift check (decision 034 §6) | decision 034（2 處）；[`034-freeze-record.json`](decisions/034-freeze-record.json) 的 `code_commit` |
| `c024b59` | `937b68f` | feat: Study 2 formal results (decision 034) | decision 034 |
| `23ef189` | `09a1e28` | feat: Study 3 dev review and estimate tool (decision 036 §5 C, §7) | [decision 036](decisions/036-study3-proposal.md) |
| `773cd1a` | `e4738fb` | feat: Study 3 analysis, reports and freeze-record tool (decision 036 §8 step 4, §9) | decision 036；`tasks/suites.py`、`tests/test_study3_runs.py` 的註解 |
| `b512397` | `7dff910` | docs: Study 3 local dev review (decision 036 §5 C, §7) | decision 036；[`036-freeze-record.json`](decisions/036-freeze-record.json) 的 `code_commit`；`tasks/suites.py` 的註解 |
| `350d8c2` | `6438453` | docs: record the user's decision to keep the pre-registered Study 3 compare wording | [decision 038](decisions/038-readme-caveats-and-compare-note-correction.md) |

凍結紀錄的完整編號：

- `034-freeze-record.json`：`a13f300feb8653eb371c01d1d156788f59d51b55` → `10aa730e62a8fd3aa80645ec84c2e350d9d1dfcc`
- `036-freeze-record.json`：`b512397b7702def1d03f20b38db75bedb5e75c73` → `7dff9107e1035e1ccaa45fb341baaa729961c823`
