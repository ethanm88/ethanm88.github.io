# ethanm88.github.io

Personal website of Ethan Mendes, built with the [al-folio](https://github.com/alshedivat/al-folio) Jekyll theme.

## Editing content

- **About page**: `_pages/about.md` (photo: `assets/img/prof_pic.jpeg`)
- **Publications**: `_bibliography/papers.bib` — add `selected = {true}` to show a paper on the home page; `award_name`/`award` add an award badge.
- **Coauthor links**: `_data/coauthors.yml`
- **News**: one Markdown file per item in `_news/`
- **Blog posts**: `_posts/YYYY-MM-DD-title.md`
- **Social links**: `_data/socials.yml`
- **Site settings**: `_config.yml`

## Deployment

Pushing to `master` runs `.github/workflows/deploy.yml`, which builds the site and pushes it to the `gh-pages` branch.
In the repository's **Settings → Pages**, the source must be set to **Deploy from a branch → `gh-pages` / (root)**.

## Local preview

Requires Ruby 3.x:

```bash
bundle install
bundle exec jekyll serve   # http://localhost:4000
```
