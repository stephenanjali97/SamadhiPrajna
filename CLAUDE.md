# Project context for Claude Code

## Who this is for
Anjali Stephen (Bengaluru). Chemistry graduate (BSc Hons, St. Stephen's College). Building a career in data analysis and data science and applying for entry-level roles. She knows Python, pandas, scikit-learn, Git and R basics. She does not yet know SQL.

## What is in this folder
- `repo/` is the GitHub repository `stephenanjali97/SamadhiPrajna`: `projects/` (two original analyses), `coursework/` (two course notebooks, clearly labelled as coursework), `README.md`, `requirements.txt`.
- `site/` is the portfolio site (`index.html` plus `img/`), meant for GitHub Pages at `stephenanjali97.github.io`.
- `resume.md` is the current resume text.

## Rules for any work here
1. **Honesty first.** Only list skills, projects and results that are true and that Anjali can explain in an interview. Course notebooks stay in `coursework/` and are credited to their source. Never present them as original projects.
2. **Every project follows the same shape:** one concrete question, the data, what was done, what was found, how it was checked (`checks.py`), limits, how to run it. Scope claims precisely and report numbers from a run, never from memory.
3. **Checks before claims.** Use repeated cross-validation and a held-out test. Compare against a simple baseline. Say when two models are effectively tied.
4. **Keep numbers consistent** across `README.md` files, `site/index.html` and `resume.md`. If a result changes, update all three.
5. **Privacy.** No phone number or home address on the public site. Do not add personal or medical details anywhere public.
6. **Run scripts from their own folder:** `python analysis.py`, then `python checks.py`. Datasets used so far ship with scikit-learn, so nothing needs downloading.

## Open tasks, in order
1. Upload `repo/` to GitHub (SamadhiPrajna) and `site/` to a repo named `stephenanjali97.github.io`, then turn on Pages. Check that every link on the site and resume works.
2. Add a SQL project (for example, load a public dataset into SQLite and answer five business questions with queries), with its own README and checks.
3. Rebuild the "Flavours and Food Pairing" notebook as an original project once `recipes.csv` (IBM course dataset) is available locally: own question, cross-validation, feature importance, limits, README.
4. Keep the resume to one page. Add each finished project with one line on the question, one on the method and one on the result.
