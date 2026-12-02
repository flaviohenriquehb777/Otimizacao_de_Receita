"""Tracking de experimentos e artefatos com ClearML (substitui o DagsHub).

Este é o gancho oficial de tracking do projeto e é **não-bloqueante**: sem
credenciais ClearML disponíveis, `setup_clearml` devolve `None` e o treino segue
normalmente com a trilha local do MLflow (`mlruns/`).

Uso (via pipeline de treino)::

    uv run python -m src.modeling.train_pipeline --clearml
"""

from __future__ import annotations

import contextlib
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any

# Nome do projeto no ClearML == nome do repositório GitHub (mesmo workspace).
PROJECT_NAME = "Otimizacao_de_Receita"


def setup_clearml(task_name: str, project_name: str = PROJECT_NAME) -> Any | None:
    """Inicializa uma Task do ClearML; devolve ``None`` se indisponível.

    Nunca levanta exceção: um ambiente sem ``~/clearml.conf`` ou sem credenciais
    não pode derrubar o pipeline — apenas deixa de publicar no ClearML.
    """
    try:
        from clearml import Task

        return Task.init(project_name=project_name, task_name=task_name)
    except Exception as erro:  # pragma: no cover - depende do ambiente/credenciais
        warnings.warn(
            f"ClearML indisponível ({erro}); seguindo sem tracking remoto.",
            stacklevel=2,
        )
        return None


def _conectar_params(task: Any, resultado: dict[str, Any]) -> None:
    """Registra os hiperparâmetros do campeão como um objeto de configuração."""
    params = {"modelo": resultado["modelo"], **resultado["params"]}
    with contextlib.suppress(Exception):
        task.connect(params, name="hiperparametros")


def _reportar_metricas(task: Any, resultado: dict[str, Any]) -> None:
    """Reporta as métricas de validação (por candidato) e de teste (do campeão)."""
    logger = task.get_logger()
    for candidato in resultado["candidatos"]:  # type: ignore[union-attr]
        nome = str(candidato["modelo"])
        for chave, valor in candidato["validacao"].items():  # type: ignore[union-attr]
            with contextlib.suppress(Exception):
                logger.report_scalar(
                    title=f"validacao/{chave}",
                    series=nome,
                    value=float(valor),
                    iteration=0,
                )
    for chave, valor in resultado["teste"].items():  # type: ignore[union-attr]
        with contextlib.suppress(Exception):
            logger.report_scalar(
                title=f"teste/{chave}",
                series=str(resultado["modelo"]),
                value=float(valor),
                iteration=0,
            )


def _subir_artefatos(task: Any, caminhos: list[Path]) -> None:
    """Anexa os artefatos do treino à Task (best-effort por artefato)."""
    for caminho in caminhos:
        with contextlib.suppress(Exception):
            task.upload_artifact(name=Path(caminho).name, artifact_object=str(caminho))


def _registrar_modelo(task: Any, model_path: Path, nome: str, framework: str) -> None:
    """Publica o modelo no Model Registry do ClearML.

    ``OutputModel.update_weights`` **move** o arquivo (apaga o original!). Por
    isso enviamos sempre uma cópia temporária e removemos o temp no fim.
    """
    origem = Path(model_path)
    if not origem.exists():
        return
    temp_dir = tempfile.mkdtemp(prefix="clearml_model_")
    copia = Path(temp_dir) / origem.name
    try:
        shutil.copy2(origem, copia)
        from clearml import OutputModel

        output_model = OutputModel(task=task, name=nome, framework=framework)
        output_model.update_weights(weights_filename=str(copia))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def log_final_model_to_clearml(
    resultado: dict[str, Any],
    *,
    caminhos: list[Path] | None = None,
    model_path: Path | None = None,
    project_name: str = PROJECT_NAME,
    task_name: str = "train_pipeline",
    framework: str = "scikit-learn",
) -> str | None:
    """Publica o treino no ClearML: hiperparâmetros, métricas, artefatos e modelo.

    Retorna o id da Task publicada, ou ``None`` se o ClearML estiver
    indisponível (fail-open — o pipeline nunca é interrompido por isso).
    """
    task = setup_clearml(task_name=task_name, project_name=project_name)
    if task is None:
        return None

    try:
        _conectar_params(task, resultado)
        _reportar_metricas(task, resultado)
        _subir_artefatos(task, caminhos or [])
        if model_path is not None:
            nome = f"{resultado['modelo']}-{resultado.get('hash_dados', 'model')}"
            _registrar_modelo(task, Path(model_path), nome, framework)
        print(f"[ClearML] Task publicada: {task.id}")
    finally:
        with contextlib.suppress(Exception):
            task.close()
    return str(getattr(task, "id", "")) or None
