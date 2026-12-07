# Git workflow for Echo

Git records the history of your project. GitHub hosts a copy of that repository online. They are related, but they are not the same thing.

## 1. Check Git is installed

```bash
git --version
```

On macOS, if Git is unavailable, install Apple's Command Line Tools:

```bash
xcode-select --install
```

## 2. Configure your commit identity (once per Mac account)

Use the name and email address you want associated with your commits. The email can be your GitHub noreply address if you prefer not to expose your personal email.

```bash
git config --global user.name "Your Name"
git config --global user.email "YOUR_GITHUB_NOREPLY_OR_EMAIL"
git config --global init.defaultBranch main
```

Verify the values:

```bash
git config --global --list
```

## 3. Initialise Echo (once)

Run these commands from the Echo repository root, the directory containing `pyproject.toml`. First check whether this is already a repository:

```bash
git status
```

- If Git prints a branch and a status, a repository already exists. **Do not run `git init` again.**
- If Git says this is not a repository, initialise it:

```bash
git init -b main
```

## 4. Understand what should be committed

Commit source code, tests, documentation, configuration and `uv.lock`. The lockfile is important because it records the exact resolved dependency versions.

Do not commit:

- `.venv/` or Python cache files;
- downloaded MIMII recordings or other raw audio;
- generated/intermediate audio and large feature arrays;
- trained model weights/checkpoints and experiment outputs;
- `.env` files, tokens or passwords.

The repository `.gitignore` contains rules for these items. Git ignore rules do not remove files that were already committed. Always inspect the staging area before committing.

## 5. Make the first commit

After running `uv sync` (so `uv.lock` exists) and the tests, run:

```bash
git status --short
git add .
git diff --cached --stat
git diff --cached
git commit -m "chore: initialize Echo project"
```

`git add` stages changes; `git commit` records the staged snapshot in local history. A commit is local until you push it.

## 6. Connect GitHub and publish

Create an empty repository named `Echo` under the `KarouROk` GitHub account. Do not ask GitHub to add a README, license or `.gitignore`, because those files already exist locally. Then run:

```bash
git remote add origin https://github.com/KarouROk/Echo.git
git remote -v
git push -u origin main
```

The `origin` remote is the nickname for the GitHub repository. `git push` uploads your local commits. The `-u` option sets the upstream so future pushes can usually be done with `git push`.

If `origin` already exists, inspect it with `git remote -v`; do not add a duplicate.

## 7. Everyday development loop

For each small piece of work:

```bash
git status
# edit code and tests
uv run pytest
git diff
git add <files-you-intend-to-commit>
git diff --cached
git commit -m "feat: describe the change"
git push
```

Use commit messages that describe the change, for example:

- `docs: document MIMII dataset layout`
- `feat: add validated audio loading`
- `test: cover audio segmentation boundaries`
- `fix: handle empty audio input`

For a larger change, create a separate branch (for example, `feat/audio-loading`) and merge it through a pull request. For now, working directly on `main` is acceptable while learning Git and working alone, provided you commit frequently and keep the repository pushed.

## 8. Useful commands

```bash
git status                 # what changed?
git log --oneline          # recent commit history
git diff                   # unstaged changes
git diff --cached          # staged changes
git restore <file>         # discard unstaged edits to a file
git restore --staged <file> # unstage a file without deleting edits
git remote -v              # show connected remotes
```

Be careful: `git restore <file>` discards local edits to that file. Do not run destructive Git commands unless you understand what they will remove.
