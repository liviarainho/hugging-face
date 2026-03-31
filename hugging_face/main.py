from huggingface_hub import HfApi, login

login(token="")

api = HfApi()

repo_url = api.create_repo(
    repo_id="liviarainhoo/fraude",
    repo_type="model",
    exist_ok=True,
    private=False
)
print(f"Repositório: {repo_url}")