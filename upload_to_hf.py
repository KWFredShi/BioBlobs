"""Upload outputs/mil to a private Hugging Face dataset repo."""

from huggingface_hub import HfApi, login

token = input("Enter your HF token (write access): ").strip()
username = input("Enter your HF username: ").strip()

repo_id = f"{username}/BioBlobs-mil"

login(token=token)

api = HfApi()
api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)

print(f"Uploading outputs/mil to https://huggingface.co/datasets/{repo_id} ...")
api.upload_large_folder(
    folder_path="outputs/mil",
    repo_id=repo_id,
    repo_type="dataset",
)
print("Done!")
