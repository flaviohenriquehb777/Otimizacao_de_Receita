"""Tracking de experimentos e artefatos com ClearML (substitui o DagsHub).

Este é o gancho oficial de tracking do projeto e é **não-bloqueante**: sem
credenciais ClearML disponíveis, `setup_clearml` devolve `None` e o treino segue
normalmente com a trilha local do MLflow (`mlruns/`). Qualquer falha de logging
no ClearML (rede, credenciais, API) é absorvida: o treino nunca é interrompido.

Uso (via pipeline de treino)::

    uv run python -m src.modeling.train_pipeline --clearml

Divisão de responsabilidades no ClearML
---------------------------------------
``TASKS → SCALARS`` — histórico completo e comparação: métricas de validação de
**todos os candidatos** (``validacao/<métrica>``) e as métricas de teste do
campeão (``teste/<métrica>``). Cada execução gera uma nova Task (histórico
preservado, nunca apagado).

``MODELS → SCALARS`` — **resumo enxuto do campeão**, apenas do conjunto de
avaliação de *holdout* (split ``teste``, dado nunca visto no treino). Nunca se
publica métrica de treino/validação como se fosse holdout. O modelo também
recebe metadados de linhagem (artefato, commit, seed, definição do holdout).

Política de versionamento do Model Registry
-------------------------------------------
* **Um OutputModel imutável por execução**, nomeado de forma determinística pelo
  conteúdo: ``<modelo>-<hash_dados>`` (append-only — nenhum modelo é sobrescrito,
  arquivado ou excluído automaticamente). O histórico das Tasks é preservado.
* **Sem ``publish()``**: o modelo permanece mutável (tags/metadados), evitando
  criar uma versão imutável que colidiria com execuções futuras.
* **Campeão ativo fácil de localizar**: o modelo recebe as tags ``campeao``,
  ``alvo:<alvo>``, ``criterio:lucro_politica_validacao`` e ``holdout:<período>``.
  O campeão ativo é o modelo **mais recente** com a tag ``campeao`` — encontrável
  por filtro, sem remover tags de modelos antigos.
* ``update_weights`` **move** o arquivo recebido, por isso ele sempre parte de
  uma cópia temporária.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any

# Nome do projeto no ClearML == nome do repositório GitHub (mesmo workspace).
PROJECT_NAME = "Otimizacao_de_Receita"

# Resumo ENXUTO do campeão para MODELS → SCALARS, restrito ao HOLDOUT (split
# ``teste``). Detalhes, comparação entre candidatos e histórico de execuções
# ficam em TASKS → SCALARS. Mapeia título do gráfico -> métricas do bloco `teste`.
SCALARES_HOLDOUT: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("teste_holdout/demanda", ("rmse", "mae", "r2")),
    (
        "teste_holdout/negocio",
        (
            "uplift_pct",
            "lucro_politica",
            "lucro_baseline",
            "desconto_medio",
            "pct_linhas_com_desconto",
        ),
    ),
)

# Contexto das unidades — evita ambiguidade no Model Registry.
UNIDADES_HOLDOUT: dict[str, str] = {
    "rmse": "unidades de venda/dia",
    "mae": "unidades de venda/dia",
    "r2": "adimensional (0–1)",
    "uplift_pct": "% sobre o lucro do preço de tabela",
    "lucro_politica": "R$ por linha (SKU×dia)",
    "lucro_baseline": "R$ por linha (SKU×dia)",
    "desconto_medio": "fração do preço (0–1)",
    "pct_linhas_com_desconto": "fração das linhas (0–1)",
}

_CRITERIO_SELECAO = "lucro_politica_validacao"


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


def _registrar_modelo(
    task: Any, model_path: Path, nome: str, framework: str, tags: list[str]
) -> Any | None:
    """Cria o OutputModel do campeão no Model Registry e envia os pesos.

    ``OutputModel.update_weights`` **move** o arquivo (apaga o original!). Por
    isso enviamos sempre uma cópia temporária e removemos o temp no fim.

    ``OutputModel`` sem ``base_model_id`` sempre cria um modelo novo: um modelo
    por execução (append-only, sem sobrescrever). Devolve o modelo criado, ou
    ``None`` se o artefato não existir.
    """
    origem = Path(model_path)
    if not origem.exists():
        return None
    temp_dir = tempfile.mkdtemp(prefix="clearml_model_")
    copia = Path(temp_dir) / origem.name
    try:
        shutil.copy2(origem, copia)
        from clearml import OutputModel

        output_model = OutputModel(task=task, name=nome, framework=framework, tags=tags)
        output_model.update_weights(weights_filename=str(copia))
        return output_model
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _reportar_scalares_do_modelo(output_model: Any, resultado: dict[str, Any]) -> None:
    """Publica o resumo ENXUTO do campeão em MODELS → SCALARS.

    Apenas o bloco ``teste`` (holdout) é publicado no objeto do modelo. Métricas
    ausentes são ignoradas; cada chamada é best-effort (falha isolada não
    interrompe as demais nem o treino).
    """
    teste = resultado.get("teste") or {}
    for titulo, chaves in SCALARES_HOLDOUT:
        for chave in chaves:
            if chave not in teste:
                continue
            with contextlib.suppress(Exception):
                output_model.report_scalar(
                    title=titulo,
                    series=chave,
                    value=float(teste[chave]),
                    iteration=0,
                )


def _definir_metadados_do_modelo(
    output_model: Any,
    resultado: dict[str, Any],
    proveniencia: dict[str, Any] | None,
) -> None:
    """Anexa metadados de linhagem e contexto do holdout ao modelo campeão."""
    prov = proveniencia or {}
    periodos = resultado.get("periodos") or {}
    periodo_teste = periodos.get("teste")
    verso = resultado.get("hash_dados", prov.get("hash_dados", ""))
    metadados: dict[str, str] = {
        "alvo": str(prov.get("alvo", "")),
        "modelo": str(resultado.get("modelo", "")),
        "criterio_selecao": _CRITERIO_SELECAO,
        "conjunto_avaliacao": "teste (holdout — dado nunca visto no treino)",
        "periodo_teste": " → ".join(map(str, periodo_teste)) if periodo_teste else "",
        "seed": str(prov.get("seed", "")),
        "commit": str(prov.get("commit", "")),
        "hash_dados": str(verso),
        "versao_artefato": f"{resultado.get('modelo', '')}:{verso}",
        "gerado_em": str(prov.get("gerado_em", "")),
        "linhas_por_split": json.dumps(resultado.get("splits", {}), ensure_ascii=False),
        "unidades": json.dumps(UNIDADES_HOLDOUT, ensure_ascii=False),
    }
    for chave, valor in metadados.items():
        if valor:
            with contextlib.suppress(Exception):
                output_model.set_metadata(chave, valor)


def _publicar_modelo_campeao(
    task: Any,
    resultado: dict[str, Any],
    model_path: Path,
    framework: str,
    proveniencia: dict[str, Any] | None,
) -> Any | None:
    """Registra o modelo campeão (um por execução) com escalares e metadados."""
    prov = proveniencia or {}
    periodos = resultado.get("periodos") or {}
    periodo_teste = periodos.get("teste")
    holdout = " → ".join(map(str, periodo_teste)) if periodo_teste else "holdout"
    nome = f"{resultado['modelo']}-{resultado.get('hash_dados', 'model')}"
    tags = [
        "campeao",
        f"alvo:{prov.get('alvo', 'desconhecido')}",
        f"criterio:{_CRITERIO_SELECAO}",
        f"holdout:{holdout}",
    ]
    modelo = _registrar_modelo(task, model_path, nome, framework, tags)
    if modelo is None:
        return None
    _reportar_scalares_do_modelo(modelo, resultado)
    _definir_metadados_do_modelo(modelo, resultado, prov)
    return modelo


def log_final_model_to_clearml(
    resultado: dict[str, Any],
    *,
    caminhos: list[Path] | None = None,
    model_path: Path | None = None,
    proveniencia: dict[str, Any] | None = None,
    project_name: str = PROJECT_NAME,
    task_name: str = "train_pipeline",
    framework: str = "scikit-learn",
) -> str | None:
    """Publica o treino no ClearML: hiperparâmetros, métricas, artefatos e modelo.

    Publica a Task (histórico/comparação em TASKS → SCALARS) e o OutputModel do
    campeão (resumo do holdout em MODELS → SCALARS + metadados). Tudo best-effort:
    qualquer falha de logging no ClearML é absorvida e o treino segue.

    Retorna o id da Task publicada, ou ``None`` se o ClearML estiver
    indisponível (fail-open — o pipeline nunca é interrompido por isso).
    """
    task = setup_clearml(task_name=task_name, project_name=project_name)
    if task is None:
        return None

    modelo = None
    try:
        _conectar_params(task, resultado)
        _reportar_metricas(task, resultado)
        _subir_artefatos(task, caminhos or [])
        if model_path is not None:
            # Fail-open: uma falha ao registrar o modelo (rede/API) não pode
            # derrubar o treino — os artefatos já foram gravados em disco.
            with contextlib.suppress(Exception):
                modelo = _publicar_modelo_campeao(
                    task, resultado, Path(model_path), framework, proveniencia
                )
        print(f"[ClearML] Task publicada: {task.id}")
        if modelo is not None:
            with contextlib.suppress(Exception):
                print(f"[ClearML] Modelo campeão: {modelo.id} — {modelo.url}")
    finally:
        with contextlib.suppress(Exception):
            task.close()
    return str(getattr(task, "id", "")) or None
