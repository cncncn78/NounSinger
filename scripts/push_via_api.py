#!/usr/bin/env python3
"""Push the working tree to GitHub through the Git Data REST API.

Why this script exists
----------------------
The network of this development machine intermittently blocks ``github.com``
(git smart HTTP) while ``api.github.com`` stays reachable, so a plain
``git push`` fails with ``Recv failure: Connection was reset``.  This script
builds the commit server-side through the Git Data REST API:

  1. read the remote branch head and its tree,
  2. upload only the blobs whose content changed (content addressed; blobs that
     already exist in the repository are reused),
  3. create a tree based on the remote tree, create a commit and fast-forward the
     branch.

It works for both SHA-1 and SHA-256 repositories (GitHub supports both object
formats; the digest algorithm is chosen from the length of the remote head sha).

Usage::

    python scripts/push_via_api.py --token <PAT> --message-file MSG [--dry-run]

The token is only used in memory and is never written to disk or to the git
configuration.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import pathlib
import subprocess
import sys
import time

import requests

API = 'https://api.github.com'
REPO = 'cncncn78/NounSinger'
GIT = 'C:/Program Files/Git/cmd/git.exe'


def git_blob_sha(content: bytes, object_format: str = 'sha1') -> str:
    """GitHub blob sha: ``<object_format>('blob <len>\\0' + content)``."""
    header = f'blob {len(content)}\0'.encode()
    digest = hashlib.new(object_format)
    digest.update(header)
    digest.update(content)
    return digest.hexdigest()


def run_git(args, cwd) -> str:
    result = subprocess.run(
        [GIT, *args], cwd=cwd, capture_output=True, text=True, encoding='utf-8',
    )
    if result.returncode != 0:
        raise RuntimeError(f'git {" ".join(args)} failed: {result.stderr}')
    return result.stdout


class GitHub:
    def __init__(self, token: str):
        self.session = requests.Session()
        self.session.headers.update({
            'Authorization': f'Bearer {token}',
            'Accept': 'application/vnd.github+json',
            'X-GitHub-Api-Version': '2022-11-28',
            'User-Agent': 'dsh-structured-mel-push',
        })

    def _request(self, method, url, **kwargs):
        last_error = None
        for attempt in range(6):
            try:
                response = self.session.request(method, url, timeout=180, **kwargs)
            except requests.RequestException as exc:
                last_error = exc
                print(f'  network error ({exc}); retry {attempt + 1}/6', flush=True)
                time.sleep(3 + attempt * 3)
                continue
            if response.status_code >= 500 or response.status_code == 429:
                last_error = f'HTTP {response.status_code}'
                print(f'  HTTP {response.status_code}; retry {attempt + 1}/6', flush=True)
                time.sleep(3 + attempt * 4)
                continue
            if response.status_code >= 400:
                raise RuntimeError(
                    f'{method} {url} -> {response.status_code}: {response.text[:500]}'
                )
            return response.json()
        raise RuntimeError(f'{method} {url} failed after retries: {last_error}')

    def get(self, path, **kwargs):
        return self._request('GET', f'{API}/repos/{REPO}{path}', **kwargs)

    def post(self, path, payload, **kwargs):
        return self._request('POST', f'{API}/repos/{REPO}{path}', json=payload, **kwargs)

    def patch(self, path, payload, **kwargs):
        return self._request('PATCH', f'{API}/repos/{REPO}{path}', json=payload, **kwargs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--token', required=True)
    parser.add_argument('--branch', default='main')
    parser.add_argument('--message-file', required=True)
    parser.add_argument('--message', default='')
    parser.add_argument('--root', default='.')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)

    root = pathlib.Path(args.root).resolve()
    message = args.message or pathlib.Path(args.message_file).read_text(encoding='utf-8').lstrip('\ufeff')
    gh = GitHub(args.token.strip())

    user = gh._request('GET', f'{API}/user')
    print(f'| authenticated as {user["login"]}', flush=True)
    ref = gh.get(f'/git/ref/heads/{args.branch}')
    head_sha = ref['object']['sha']
    head_commit = gh.get(f'/git/commits/{head_sha}')
    base_tree = head_commit['tree']['sha']
    object_format = 'sha256' if len(head_sha) == 64 else 'sha1'
    print(f'| remote {args.branch}: {head_sha[:12]} (tree {base_tree[:12]}, {object_format})', flush=True)

    remote_tree = gh.get(f'/git/trees/{base_tree}?recursive=1')
    remote_files = {
        entry['path']: entry['sha'] for entry in remote_tree.get('tree', [])
        if entry['type'] == 'blob'
    }

    out = run_git(['-c', 'core.quotePath=false', 'ls-files', '-co', '--exclude-standard'], cwd=root)
    files = [f for f in out.splitlines() if f.strip()]
    files = [f for f in files if not f.startswith('.git') and '/.git' not in f]
    to_upload = []
    for rel_path in files:
        path = root / rel_path
        if not path.is_file():
            print(f'| WARNING missing file in working tree: {rel_path}')
            continue
        content = path.read_bytes()
        sha = git_blob_sha(content, object_format)
        if remote_files.get(rel_path) != sha:
            to_upload.append((rel_path, content, sha))
    total_bytes = sum(len(content) for _, content, _ in to_upload)
    print(f'| working tree: {len(files)} files | to upload: {len(to_upload)} blobs '
          f'({total_bytes / 1024 / 1024:.1f} MB)', flush=True)
    if args.dry_run:
        for rel_path, content, sha in to_upload:
            print(f'  {rel_path} ({len(content)} bytes)')
        return 0

    def upload_blob(item):
        rel_path, content, sha = item
        response = gh.post('/git/blobs', {
            'content': base64.b64encode(content).decode('ascii'),
            'encoding': 'base64',
        })
        if response['sha'] != sha:
            raise RuntimeError(f'blob sha mismatch for {rel_path}')
        return rel_path, len(content)

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rel_path, size in pool.map(upload_blob, to_upload):
            done += 1
            if done % 20 == 0 or done == len(to_upload):
                print(f'| uploaded {done}/{len(to_upload)} blobs', flush=True)

    tree_entries = [
        {'path': rel_path, 'mode': '100644', 'type': 'blob', 'sha': sha}
        for rel_path, _, sha in to_upload
    ]
    tree = gh.post('/git/trees', {'base_tree': base_tree, 'tree': tree_entries})
    print(f'| new tree: {tree["sha"][:12]}', flush=True)

    commit = gh.post('/git/commits', {
        'message': message,
        'tree': tree['sha'],
        'parents': [head_sha],
    })
    print(f'| new commit: {commit["sha"]}', flush=True)

    updated = gh.patch(f'/git/refs/heads/{args.branch}', {
        'sha': commit['sha'],
        'force': False,
    })
    print(f'| branch {args.branch}: {updated["object"]["sha"][:12]}', flush=True)
    print(f'| https://github.com/{REPO}/commit/{commit["sha"]}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
