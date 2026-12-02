"""Sincroniza os artefatos do pipeline com o ClearML Datasets.

Substitui o antigo remote DVC do DagsHub: o DVC continua definindo o pipeline
(`dvc.yaml` / `dvc.lock`), mas o armazenamento remoto dos binários (dados e
modelos) passa a ser um Dataset do ClearML.

Uso::

    uv run python -m src.config.sync_clearml_artifacts upload
    uv run python -m src.config.sync_clearml_artifacts download
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from src.config.clearml_tracking import PROJECT_NAME
from src.config.paths import PROJECT_ROOT

DATASET_NAME = "artifacts"

# Artefatos rastreados pelo DVC (`dvc.yaml` / `dvc.lock`), relativos à raiz.
ARTEFATOS_ARQUIVOS: tuple[str, ...] = (
    "dados/dataset_cafeterias_rj.parquet",
    "dados/dataset_cafeterias_rj_preparado.parquet",
    "models/best_model.pkl",
    "models/metrics_snapshot.json",
    "models/model_card.json",
    "models/business_curve.csv",
    "models/test_predictions.parquet",
)


def upload(project: str = PROJECT_NAME) -> None:
    """Envia os artefatos atuais para um Dataset do ClearML (cria limpo)."""
    from clearml import Dataset

    dataset = Dataset.create(dataset_name=DATASET_NAME, dataset_project=project)
    enviados = 0
    for rel in ARTEFATOS_ARQUIVOS:
        caminho = PROJECT_ROOT / rel
        if not caminho.exists():
            print(f"[skip] artefato ausente: {rel}")
            continue
        # BUG CONHECIDO: para ARQUIVOS, `dataset_path` deve ser só o diretório
        # pai — nunca o caminho completo do arquivo.
        dataset.add_files(path=str(caminho), dataset_path=Path(rel).parent.as_posix())
        enviados += 1
    if not enviados:
        raise SystemExit("Nenhum artefato encontrado. Rode 'uv run dvc repro' antes.")

    dataset.upload()
    dataset.finalize()
    print(f"[ClearML] Dataset '{DATASET_NAME}' atualizado ({enviados} artefatos).")


def download(project: str = PROJECT_NAME) -> None:
    """Restaura os artefatos do Dataset do ClearML para a árvore do projeto."""
    from clearml import Dataset

    dataset = Dataset.get(dataset_name=DATASET_NAME, dataset_project=project)
    with tempfile.TemporaryDirectory(prefix="clearml_artifacts_") as tmp:
        # BUG CONHECIDO: NÃO apontar `get_mutable_local_copy` para PROJECT_ROOT
        # (ele apaga o diretório-alvo). Baixamos para um tempdir e copiamos cada
        # artefato para o caminho correto.
        local = Path(dataset.get_mutable_local_copy(target_folder=tmp, overwrite=True))
        restaurados = 0
        for rel in ARTEFATOS_ARQUIVOS:
            origem = local / rel
            if not origem.exists():
                origem = local / Path(rel).name
            if not origem.exists():
                print(f"[skip] não encontrado no dataset: {rel}")
                continue
            destino = PROJECT_ROOT / rel
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origem, destino)
            restaurados += 1
    print(f"[ClearML] {restaurados} artefatos restaurados de '{DATASET_NAME}'.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Sincroniza os artefatos do pipeline com o ClearML Datasets."
    )
    parser.add_argument("comando", choices=["upload", "download"])
    parser.add_argument("--project", default=PROJECT_NAME)
    args = parser.parse_args(argv)

    if args.comando == "upload":
        upload(args.project)
    else:
        download(args.project)


if __name__ == "__main__":
    main()
