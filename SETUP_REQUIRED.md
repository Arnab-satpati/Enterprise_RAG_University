# One-Time Setup Required (Human Actions)

This project deploys to a **no-card, no-billing** stack using a new GitHub repository,
**Render free web services**, and **Streamlit Community Cloud**. No AWS, GCP, or Hugging Face
paid plan is required.

Work through the list in order. Do **not** paste real secrets into chat or commit them.

> Note: Hugging Face now requires a paid plan to create Docker Spaces, so this project no
> longer uses HF. Render's free web service is the replacement runtime.

---

## 0. Rotate the leaked key (do this first)

`scripts/locustfile.py` previously contained a hard-coded `RAG_API_KEY` and it is still present in
the public git history of `sourangshupal/8hr-MARATHON`.

1. Rotate/replace `RAG_API_KEY` everywhere the old value is used. Treat the old value as compromised.
2. If the old key was ever used for anything else, rotate those credentials too.
3. The current working tree no longer contains the key; CI scans the working tree with gitleaks.
   Cleaning git history is optional but recommended before the new repo becomes long-lived.

---

## 1. Free accounts (no credit card)

| Service | What to create | Free tier |
|---|---|---|
| GitHub | New empty repository for this project | Public repos: free Actions minutes |
| Render | Account linked to GitHub + free web service | 750 instance hours/month, sleeps after 15 idle minutes, no card |
| Streamlit Community Cloud | Account linked to GitHub | Free public app |
| Qdrant Cloud | Free cluster | ~1 GB |
| Jina AI | Account + API key | Free starter tokens |
| Groq | Account + API key | Rate-limited free |
| Google AI Studio | Gemini API key (fallback/judge) | Rate-limited free |
| Neon (optional) | Free Postgres | ~0.5 GB |
| Upstash (optional) | Free Redis | ~10k cmd/day |
| Logfire (optional) | Project + token | Free span quota |
| Grafana Cloud (optional) | Free stack | Free metrics |

If a provider starts asking for a card, skip it and use the documented fallbacks
(`MemorySaver`, in-memory rate limiting, no tracing).

---

## 2. New GitHub repository

Create a new **empty** repository on GitHub, for example `university-rag-free`.

From this workspace:

```powershell
git remote add neworigin https://github.com/<your-user>/<new-repo>.git
git push -u neworigin university-free-demo
```

If the repository is public, Streamlit Community Cloud and GitHub Actions are free.
If it is private, Render can still deploy it, but Streamlit Cloud may require extra
GitHub authorization.

Do not push `.env` or `.env.phase6`; both are gitignored.

---

## 3. Render free web service

Render reads `render.yaml` from the repository.

1. Sign up at `https://render.com/` with GitHub. No card is required for the free plan.
2. Click **New → Blueprint**.
3. Select the new GitHub repository and the `university-free-demo` branch.
4. Render detects `render.yaml` and creates a Docker web service named `university-rag-api`.
5. Fill the secret environment variables marked `sync: false`:

   ```text
   GROQ_API_KEY=...
   GEMINI_API_KEY=...
   JINA_API_KEY=...
   QDRANT_URL=...
   QDRANT_API_KEY=...
   RAG_API_KEY=...
   CORS_ORIGINS=        # set after Streamlit URL is known
   LOGFIRE_TOKEN=...    # optional
   ```

   Public values such as `LLM_PROVIDER=groq`, `QDRANT_COLLECTION=RAG_university`,
   rate limits, and `APP_VERSION` are already in `render.yaml`.

6. Deploy. The public URL will look like:

   ```text
   https://university-rag-api.onrender.com
   ```

7. Free services sleep after 15 minutes of inactivity and take about a minute to wake.
   Open the URL once before a demo.

Render redeploys automatically when the selected branch changes. If you want deploys only
after CI passes, configure Render's **Auto-Deploy → After CI Checks Pass** setting after
the repository is connected.

---

## 4. Streamlit Community Cloud

1. New app → new GitHub repo → branch `university-free-demo` → main file `ui/st_cloud_ui.py`.
2. Add secrets in the app settings:

   ```toml
   BACKEND_URL = "https://university-rag-api.onrender.com"
   RAG_API_KEY = "<same value as Render>"
   UI_ACCESS_CODE = "<shared code for the university>"
   LOGFIRE_TOKEN = "<optional>"
   ```

3. Copy the public Streamlit URL into the Render `CORS_ORIGINS` environment variable,
   then redeploy the Render service.
4. The Streamlit URL will look like:

   ```text
   https://<app-name>.streamlit.app
   ```

---

## 5. GitHub repository secrets

Settings → Secrets and variables → Actions:

| Secret | Used by |
|---|---|
| `BACKEND_URL` | `keepalive.yml` + `eval.yml` |
| `RAG_API_KEY` | `eval.yml` + manual smoke tests |
| `GROQ_API_KEY` | `eval.yml` judge |
| `LOGFIRE_TOKEN` (optional) | eval tracing |

Runtime secrets for the API live in **Render**, not in GitHub. GitHub holds only the values
needed by scheduled workflows.

Workflows:

- `ci.yml` — lint, tests, offline eval fixture check, production image build.
- `eval.yml` — nightly live evals with RAGAS + guardrails and `--fail-under`.
- `keepalive.yml` — warms the Render free service every 10 minutes.
- `security.yml` — gitleaks working-tree scan + advisory `pip-audit`.
- `cd.yml` — AWS ECS legacy path, now **manual dispatch only**; do not use for the free deployment.

---

## 6. Ingest the corpus (one-off)

Ingestion is **not** a long-running local service. Run it once from your machine with the
free-mode env loaded, before the student demo.

```bash
# Install full local deps once (includes ingestion parsers + torch fallback)
pip install -r requirements.txt

# Point at the Qdrant Cloud cluster + Jina key, then ingest curated corpus
export FREE_MODE=true
export LLM_PROVIDER=groq
export GROQ_API_KEY=...
export JINA_API_KEY=...
export QDRANT_URL=https://...
export QDRANT_API_KEY=...
export ALLOW_LOCAL_EMBEDDING_FALLBACK=false
python -m app.ingestion.processor DATA --wipe
```

Use the curated `DATA/true_data` corpus first to stay within the Qdrant free tier.
The API image itself does **not** include torch or ingestion parsers; ingestion happens
outside Render.

Local parity (optional, needs a running Docker daemon):

```bash
cp .env.free.example .env.free   # fill in JINA_API_KEY + GROQ_API_KEY
docker compose -f docker-compose.free.yml up --build
python -m app.services.health.connection_checker
```

---

## 7. Verification checklist

- [ ] Leaked key rotated; `gitleaks` green on the working tree.
- [ ] New GitHub repo contains the project, without `.env` or `.env.phase6`.
- [ ] Render service builds and `/health` returns 200.
- [ ] `/ready` is 200 (or only optional deps are unavailable).
- [ ] Authenticated `POST /query` returns an answer + sources.
- [ ] Streamlit app opens, access code works, answer + sources render.
- [ ] Render `CORS_ORIGINS` matches the Streamlit URL.
- [ ] `ci.yml`, `keepalive.yml`, `eval.yml`, and `security.yml` are green.
- [ ] Eval workflow produces a report and gates on thresholds.
- [ ] No credit card or billing account was required for any service.
