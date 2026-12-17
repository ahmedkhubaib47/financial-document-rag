# Contributing

Thanks for your interest in Financial Document RAG. This is a research
portfolio project by Ahmed Khubaib; issues and suggestions are
welcome, and small, focused pull requests are easiest to review.

## Ground rules

- Keep results honest and traceable: every number in the README must
  come from a committed results file or a script that regenerates it.
  Never present synthetic, stylized, or assumed inputs as market or
  production data.
- Keep the synthetic corpus labeled synthetic and the EDGAR excerpts traceable through `data/edgar/manifest.json`; do not commit raw filing HTML or any proprietary documents.
- Use American spelling in documentation and code comments.
- Do not commit credentials, personal data, or proprietary material.

## Development

1. Install dependencies as described in the README's reproducibility
   section.
2. Make your change, keeping the existing module structure and style.
3. Run the test suite and make sure it passes:

   ```bash
   python -m pytest tests -q
   ```

4. If your change affects reported results, regenerate the results
   files with the documented scripts and update the README numbers to
   match, noting the change in `CHANGELOG.md`.
