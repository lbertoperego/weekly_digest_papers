# Weekly Academic Journal Digest

A free, customizable, GitHub-hosted tool that runs every Monday morning via **GitHub Actions**, reviews newly published papers (including **Advance Articles / OnlineFirst / Early View**) across your target academic journals using **Crossref + OpenAlex**, filters and summarizes relevant ones with **Google Gemini** (with an automatic keyword-matching fallback), and emails you a clean digest organized by discipline.

## Tracked Journals (Default `config.yaml` — 24 Journals)

| Discipline | Journals |
| :--- | :--- |
| **Public Administration** | JPART, PAR, PMR, IPMJ |
| **Policy** | JPP, PPJ, JPAM |
| **Political Science** | APSR, AJPS, JOP, BJPS |
| **Economics** | AER, AEJ: Applied Economics, QJE, JPE, JLEO |
| **Management** | SMJ, AMJ, Management Science, ASQ, Organization Studies |
| **General Science** | Nature, PNAS, Science *(smartly pre-filtered to skip unrelated natural-science papers)* |

## Tracked Research Topics (Default `config.yaml`)

Bureaucratic behaviour, corruption, administrative capacity, artificial intelligence, patronage, bureaucratic selection, performance management, targeting & gaming, government reform, and strategy.

---

## Want Your Own Digest? Fork & Customize in 3 Minutes

Anyone can create their own free automated Monday digest without installing anything locally:

1. **Click `Fork`** at the top-right of this GitHub repository to create your own copy *(secrets are never shared across forks)*.
2. **Enable GitHub Actions** in your forked repo: open the **Actions** tab and click **"I understand my workflows, go ahead and enable them"**.
3. **Customize `config.yaml`** directly in GitHub's web editor (pencil icon) to choose your own journals/ISSNs, research topics, methodology tags, and keywords.
4. *(Optional)* Open `state/seen_dois.json` and reset its contents to `{}` so you receive papers from this past week too.
5. **Add your private encrypted secrets** (**Settings → Secrets and variables → Actions → New repository secret**):
   - `EMAIL_FROM`, `EMAIL_TO`, `GMAIL_APP_PASSWORD` *(and optionally a free-tier `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/)—if omitted, GitHub Models runs free automatically)*.
6. **Run your first test:** Open **Actions → Monday Journal Digest → Run workflow**. Every Monday at **07:00 UTC**, it will email you automatically!

---

## 5-Minute GitHub Setup (100% Free)

### 1. Push this folder to a GitHub repository
Create a new public or private repository on GitHub and push the contents of `weekly-journal-digest/`.

```bash
cd weekly-journal-digest
git init
git add .
git commit -m "Initial weekly journal digest setup"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

### 2. Get your free Google Gemini API key
1. Go to [Google AI Studio](https://aistudio.google.com/) and click **Get API key**.
2. Create an API key (free tier—no credit card required).

### 3. Choose your email provider

**Option A — Gmail App Password (default, zero extra accounts):**
1. Make sure **2-Step Verification** is enabled on your Google Account.
2. Search **"App Passwords"** in your Google Account settings, create one named `Journal Digest`, and copy the 16-character password.

**Option B — Resend (free tier: 3,000 emails/month):**
1. Create a free account at [resend.com](https://resend.com) and create an API key.
2. In `config.yaml`, change `email.provider` from `"gmail"` to `"resend"`.
3. Use `onboarding@resend.dev` as `EMAIL_FROM` when emailing your own Resend account address (or use your verified custom domain).

### 4. Add GitHub Repository Secrets
In your GitHub repo, go to **Settings → Secrets and variables → Actions → New repository secret** and add:

| Secret | Required? | Value |
| :--- | :--- | :--- |
| `EMAIL_FROM` | Yes | Sender Gmail address (e.g. `yourname@gmail.com`) |
| `EMAIL_TO` | Yes | Recipient email (comma-separated for multiple recipients) |
| `GMAIL_APP_PASSWORD` | Yes (for Gmail) | 16-character Gmail App Password |
| `GEMINI_API_KEY` | Optional | Free-tier Google AI Studio key *(if omitted or depleted, GitHub Actions automatically falls back to free GitHub Models `openai/gpt-4o-mini` via `GITHUB_TOKEN`, then keyword matching)* |
| `RESEND_API_KEY` | If using Resend | Your Resend API key (only if `email.provider: "resend"`) |
| `OPENALEX_API_KEY` | Optional | Free key from [openalex.org](https://openalex.org) (not needed for 22 journals) |

### 5. Run your first test right from GitHub
1. Open the **Actions** tab in your repo.
2. Click **Monday Journal Digest** → **Run workflow**.
3. Optionally check **Dry run** first (or run live to receive your first email right away!).

After that, it runs automatically every Monday at **07:00 UTC** (edit the `cron` line in `.github/workflows/monday-digest.yml` to change the day/time).

---

## Customizing Without Touching Code

Edit `config.yaml` directly on GitHub whenever you want to:
- **Add or remove journals:** Add an entry with `discipline`, `name`, `short_name`, and `issns` (find any journal's ISSN on Crossref or OpenAlex).
- **Adjust topics or strictness:** Edit `interests.profile`, `interests.topics`, `interests.keywords`, or `llm.min_relevance_score` (1–10).
- **Switch Gemini models:** Update `llm.model` (default: `gemini-3.8-flash`) or `llm.fallback_models`.
- **Switch email provider:** Change `email.provider` between `"gmail"` and `"resend"`.

---

## Local Testing

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # Fill in your keys

# Preview HTML & Markdown locally without emailing or updating state/seen_dois.json:
python -m src.main --dry-run

# Test pure keyword fallback mode without using Gemini:
python -m src.main --dry-run --keyword-only

# Run unit tests:
python -m unittest discover -s tests -v
```

---

## How Advance Articles & Duplicates Are Handled

- **Advance Articles / OnlineFirst / Early View:** Crossref is queried with `from-created-date` (when a DOI is first minted upon online publication) across both print and electronic ISSNs. Articles without an issue/print date are automatically badged **`Advance Article`** in your digest.
- **Missing Abstracts & Open Access PDFs:** OpenAlex enriches papers in batches of 45 DOIs per request to backfill abstracts and add Open Access PDF links when available.
- **No Repeat Papers:** `state/seen_dois.json` records every evaluated DOI and is committed back to the repo automatically, so an Advance Article never reappears months later when assigned to a print issue.
