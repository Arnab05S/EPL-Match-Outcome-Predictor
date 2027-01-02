# Publish and deploy

## Update the GitHub repository

Use the reviewed **source-only** package. Keep match data, downloaded provider files, model weights, training exports, credentials and local environments out of GitHub. Aggregated PNG figures and the fictional dashboard screenshot are included intentionally.

If the old README links return 404, the first fix is to add `docs/benchmark.md` and `docs/publishing.md` at exactly those paths on the default branch. A Git update preserves directory layout and dotfiles such as `.github/workflows/public-tests.yml` and `.gitignore`. For an existing repository, work in a checkout of that repository, apply the source update, remove only the superseded root implementation and test files after confirming they were moved, and review `git status --short` and `git diff --cached --stat` before committing. Keep any unrelated repository work intact.

After pushing, open the documentation link from the rendered README and check **Actions → Public tests**. The workflow runs the source-only suite and does not require private data.

## Deploy on Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and connect the GitHub account that can read the repository. Pick **Create app** and choose **Yup, I have an app**.
2. Select the repository, its default branch (often `main`), and the entry point `streamlit_app.py`. In advanced settings, choose **Python 3.12**. No secrets are needed for the fictional demo.
3. Choose an available subdomain and deploy. The source-only checkout creates a fictional model if no model is available. Never add your private data or model artifacts to the repository to make deployment work.
4. Open the generated app URL and verify the fictional-data banner and all three probability bars. If the demo is meant to be public, check it from a signed-out browser before advertising it.
5. Add this line under the README introduction, replacing the example domain with the verified app URL:

```markdown
[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://YOUR-APP.streamlit.app/)
```

See the [official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) for account setup and deployment logs. Do not commit the placeholder URL as a live link.
