from __future__ import annotations
 
import argparse
import os
from pathlib import Path
 
import joblib as jl
import numpy as np
import sklearn
from huggingface_hub import HfApi
 
 
PROJECT_DIR = Path(__file__).resolve().parent
FILES_TO_UPLOAD = ("model.pkl", "README.md", "requirements.txt")
HF_TOKEN = os.environ.get("HF_TOKEN")
 
 
def build_requirements() -> str:
    return (
        f"scikit-learn=={sklearn.__version__}\n"
        f"joblib=={jl.__version__}\n"
        f"numpy=={np.__version__}\n"
    )
 
 
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publica os artefatos do modelo no Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id",
        help="Repo completo no formato usuario/repositorio. Se omitido, usa o usuario autenticado e o nome da pasta atual.",
    )
    return parser.parse_args()
 
 
def main() -> None:
    args = parse_args()
    token = HF_TOKEN.strip()
    if not token or token == "":
        raise ValueError("Defina seu token do Hugging Face na variavel HF_TOKEN.")
 
    api = HfApi(token=token)
    if args.repo_id:
        repo_id = args.repo_id
    else:
        username = api.whoami(token=token)["name"]
        repo_id = f"{username}/{PROJECT_DIR.name}"
 
    requirements_path = PROJECT_DIR / "requirements.txt"
    requirements_path.write_text(build_requirements(), encoding="utf-8")
 
    missing_files = [name for name in FILES_TO_UPLOAD if not (PROJECT_DIR / name).exists()]
    if missing_files:
        missing = ", ".join(missing_files)
        raise FileNotFoundError(f"Arquivos obrigatorios ausentes em {PROJECT_DIR}: {missing}")
 
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, token=token)
 
    for filename in FILES_TO_UPLOAD:
        file_path = PROJECT_DIR / filename
        api.upload_file(
            path_or_fileobj=str(file_path),
            path_in_repo=filename,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"chore: add {filename}",
            token=token,
        )
        print(f"{filename} publicado")
 
    print(f"\nhttps://huggingface.co/{repo_id}")
 
 
if __name__ == "__main__":
    main()