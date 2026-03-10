"""
DRISHTI — Upload model weights to HuggingFace (shard-by-shard)
================================================================
Run this on ANY machine with ~10GB free disk — it downloads one shard
at a time, uploads it immediately, then deletes it. No full model needed.

Usage:
    pip install huggingface_hub hf_transfer
    python scripts/upload_models.py

Or upload a specific model only:
    python scripts/upload_models.py --target drishti-think-x1
"""

import os, sys, shutil, argparse
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'  # faster

from huggingface_hub import HfApi, hf_hub_download, list_repo_files, create_repo

HF_TOKEN  = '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'
HF_USER   = 'red1-for-hek'
SHARD_DIR = '/tmp/drishti_shard'   # only ~5GB needed at a time

REPOS = {
    'drishti-fast-red1': 'Qwen/Qwen2.5-7B-Instruct',
    'drishti-think-x1':  'Qwen/QwQ-32B',
    'drishti-coder-x1':  'Qwen/Qwen2.5-Coder-32B-Instruct',
    'drishti-red1-s1':   'deepseek-ai/DeepSeek-R1-Distill-Llama-70B',
    'drishti-ilm-x1':    'Qwen/Qwen2.5-72B-Instruct',
    'drishti-vision-x1': 'Qwen/Qwen2.5-VL-72B-Instruct',
    'drishti-smart-x1':  'Qwen/Qwen2.5-32B-Instruct',
}

SKIP_PATTERNS = ('.pt', '.bin', 'original/', 'consolidated.')

def should_skip(filename: str) -> bool:
    return any(filename.endswith(p) or filename.startswith(p) for p in SKIP_PATTERNS)

def upload_model(api: HfApi, dest_name: str, source_id: str):
    dest_id = f'{HF_USER}/{dest_name}'
    print(f'\n{"="*60}')
    print(f'  Source : {source_id}')
    print(f'  Dest   : {dest_id}')
    print(f'{"="*60}')

    # Ensure dest repo exists
    try:
        create_repo(dest_id, repo_type='model', exist_ok=True,
                    private=False, token=HF_TOKEN)
    except Exception as e:
        print(f'  [warn] create_repo: {e}')

    # Get already-uploaded files so we can resume interrupted runs
    try:
        already_uploaded = set(list_repo_files(dest_id, token=HF_TOKEN))
        print(f'  Already uploaded : {len(already_uploaded)} files (will skip)')
    except Exception:
        already_uploaded = set()

    # Get full file list from source
    all_files = [f for f in list_repo_files(source_id, token=HF_TOKEN)
                 if not should_skip(f)]
    to_upload  = [f for f in all_files if f not in already_uploaded]

    print(f'  Total files      : {len(all_files)}')
    print(f'  Left to upload   : {len(to_upload)}\n')

    os.makedirs(SHARD_DIR, exist_ok=True)

    for i, filename in enumerate(to_upload, 1):
        print(f'  [{i}/{len(to_upload)}] {filename}')
        local_path = None
        try:
            # Download single shard
            local_path = hf_hub_download(
                repo_id=source_id,
                filename=filename,
                token=HF_TOKEN,
                local_dir=SHARD_DIR,
                local_files_only=False,
            )
            # Upload it immediately
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=filename,
                repo_id=dest_id,
                repo_type='model',
                token=HF_TOKEN,
                commit_message=f'shard {i}/{len(to_upload)}',
            )
            print(f'         ✅ uploaded')
        except Exception as e:
            print(f'         ❌ FAILED: {e}')
            print(f'         Skipping — re-run script to retry this file')
        finally:
            # Delete shard immediately to free disk
            if local_path and os.path.exists(local_path):
                os.remove(local_path)
            # Also clean any stale cache HF left behind
            hf_cache = os.path.join(SHARD_DIR, '.cache')
            if os.path.exists(hf_cache):
                shutil.rmtree(hf_cache, ignore_errors=True)

    print(f'\n✅ {dest_name} complete → https://huggingface.co/{dest_id}\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', type=str, default=None,
                        help='Upload only this model (e.g. drishti-think-x1)')
    args = parser.parse_args()

    api = HfApi(token=HF_TOKEN)
    me = api.whoami()
    print(f'Logged in as: {me["name"]}')

    targets = REPOS if args.target is None else {args.target: REPOS[args.target]}

    if args.target and args.target not in REPOS:
        print(f'Unknown target: {args.target}')
        print(f'Valid targets: {list(REPOS.keys())}')
        sys.exit(1)

    for dest_name, source_id in targets.items():
        upload_model(api, dest_name, source_id)

    print('\n🎉 All done! https://huggingface.co/red1-for-hek')


if __name__ == '__main__':
    main()
