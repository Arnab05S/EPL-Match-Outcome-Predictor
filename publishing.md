# GitHub publication checklist

Use the **source-only** ZIP, not the full OpenClaw workspace ZIP or the private predictor archive. Extract it into a clean folder. Keep the private EPL data, training CSV, model weights, reports, credentials and local environments out of the repository.

1. Follow the README demo and smoke-test commands in the clean folder.
2. Initialize Git and review every path staged for publication:

```powershell
 git init -b main
 git add -- .
 git diff --cached --stat
 git status --short
```

3. Choose visibility and, if you want to grant reuse rights, a code license you are authorized to apply. No license is added automatically and a code license would not cover third-party datasets.
4. Create an empty GitHub repository (suggested name: `epl-match-outcome-predictor`). Do not pre-populate it with a README if following these commands. Replace the example URL with the URL GitHub gives you:

```powershell
 git commit -m "Add EPL match outcome predictor"
 git remote add origin https://github.com/YOUR-USERNAME/epl-match-outcome-predictor.git
 git push -u origin main
```

Never paste GitHub credentials into project files. After pushing, open the repository and verify the README, file list, and visibility. The benchmark notes describe research inputs that are not part of the repository.
