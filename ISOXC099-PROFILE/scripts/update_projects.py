import json
import os
import urllib.request
from datetime import datetime

USERNAME = os.getenv("GITHUB_USERNAME", "iSOXC099")
TOKEN = os.getenv("GITHUB_TOKEN", "")
README = "README.md"
START = "<!-- PROJECTS:START -->"
END = "<!-- PROJECTS:END -->"

url = f"https://api.github.com/users/{USERNAME}/repos?sort=updated&direction=desc&per_page=100&type=public"
headers = {
    "Accept": "application/vnd.github+json",
    "User-Agent": "profile-project-scanner",
}
if TOKEN:
    headers["Authorization"] = f"Bearer {TOKEN}"

request = urllib.request.Request(url, headers=headers)
with urllib.request.urlopen(request, timeout=30) as response:
    repos = json.load(response)

# Ignore forks and archived repositories; show the latest 6 public projects.
repos = [r for r in repos if not r.get("fork") and not r.get("archived")]
repos = repos[:6]

cards = []
for repo in repos:
    name = repo["name"]
    description = repo.get("description") or "A project by iSOXC099."
    description = description.replace("|", "\\|").replace("\n", " ").strip()
    language = repo.get("language") or "Project"
    updated = repo.get("updated_at", "")[:10]
    cards.append(
        f"### [{name}]({repo['html_url']})\n"
        f"{description}\n\n"
        f"`{language}` · Updated `{updated}` · ⭐ {repo.get('stargazers_count', 0)}\n"
    )

content = "\n".join(cards) if cards else "_No public repositories found yet._"
with open(README, "r", encoding="utf-8") as file:
    readme = file.read()

if START not in readme or END not in readme:
    raise SystemExit("README project markers are missing.")

before, remainder = readme.split(START, 1)
_, after = remainder.split(END, 1)
new_readme = f"{before}{START}\n{content}\n{END}{after}"

with open(README, "w", encoding="utf-8") as file:
    file.write(new_readme)

print(f"Updated project archive for {USERNAME} at {datetime.utcnow().isoformat()}Z")
