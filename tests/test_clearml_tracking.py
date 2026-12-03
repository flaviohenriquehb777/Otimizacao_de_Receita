"""Testes mockados do gancho ClearML (MODELS → SCALARS, fail-open, sem duplicatas).

Nenhum teste toca a rede nem cria modelos reais: ``clearml.Task`` e
``clearml.OutputModel`` são substituídos por mocks. O contrato protegido aqui é:

* os escalares do campeão são registrados **no objeto do modelo** (e só holdout);
* uma falha de logging no ClearML **não derruba o treino** (fail-open);
* o fluxo cria **um único** OutputModel por execução.
"""

from __future__ import annotations

from unittest import mock

import pytest

from src.config import clearml_tracking as ct


def _resultado() -> dict:
    """Pacote de resultados com o formato real do ``treinar_e_avaliar``."""
    return {
        "modelo": "RidgeCV",
        "params": {"alphas": "logspace(-3,3,13)"},
        "candidatos": [
            {
                "modelo": "RidgeCV",
                "params": {"alphas": "logspace(-3,3,13)"},
                "validacao": {"rmse": 0.7874939908, "mae": 0.4657419248, "r2": 0.8853},
            },
            {
                "modelo": "RandomForest",
                "params": {"n_estimators": 300},
                "validacao": {"rmse": 0.6415183520, "mae": 0.3399167383, "r2": 0.9239},
            },
        ],
        "teste": {
            "rmse": 0.843921759699341,
            "mae": 0.489515983176415,
            "r2": 0.8965845061549387,
            "mae_ratio": 0.2615490117007923,
            "lucro_baseline": 156.42989353555586,
            "lucro_politica": 162.12458420084633,
            "uplift_pct": 3.6404107530739234,
            "desconto_medio": 0.051077898550724636,
            "pct_linhas_com_desconto": 0.5287590579710145,
        },
        "hash_dados": "f495cd37a2149bc6",
        "splits": {"treino": 26256, "validacao": 4416, "teste": 4416},
        "periodos": {
            "treino": ["2024-01-01", "2025-06-30"],
            "validacao": ["2025-07-01", "2025-09-30"],
            "teste": ["2025-10-01", "2025-12-31"],
        },
    }


_PROVENIENCIA = {
    "alvo": "quantidade_vendida_dia",
    "seed": 42,
    "gerado_em": "2026-12-02T16:20:39+00:00",
    "commit": "abc123",
    "hash_dados": "f495cd37a2149bc6",
    "linhas_por_split": {"treino": 26256, "validacao": 4416, "teste": 4416},
    "periodos": {
        "teste": ["2025-10-01", "2025-12-31"],
    },
}


@pytest.fixture
def mocks_clearml(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Substitui ``Task`` e ``OutputModel`` do SDK por mocks controláveis."""
    task = mock.MagicMock()
    task.id = "task-123"
    logger = mock.MagicMock()
    task.get_logger.return_value = logger

    task_cls = mock.MagicMock()
    task_cls.init.return_value = task

    modelo = mock.MagicMock()
    modelo.id = "model-456"
    modelo.url = "https://app.clear.ml/models/model-456"
    output_model_cls = mock.MagicMock(return_value=modelo)

    monkeypatch.setattr("clearml.Task", task_cls)
    monkeypatch.setattr("clearml.OutputModel", output_model_cls)
    return {
        "task": task,
        "logger": logger,
        "modelo": modelo,
        "OutputModel": output_model_cls,
    }


def _pkl(tmp_path):
    caminho = tmp_path / "best_model.pkl"
    caminho.write_bytes(b"modelo-fake")
    return caminho


def _scalares(modelo) -> dict[tuple[str, str], float]:
    return {
        (chamada.kwargs["title"], chamada.kwargs["series"]): chamada.kwargs["value"]
        for chamada in modelo.report_scalar.call_args_list
    }


def _metadados(modelo) -> dict[str, str]:
    return {args[0]: args[1] for args, _ in modelo.set_metadata.call_args_list}


def test_escalares_do_campeao_vao_para_o_objeto_do_modelo(
    mocks_clearml, tmp_path
) -> None:
    """MODELS → SCALARS recebe o resumo do holdout no objeto do modelo campeão."""
    ct.log_final_model_to_clearml(
        _resultado(), model_path=_pkl(tmp_path), proveniencia=_PROVENIENCIA
    )

    escalares = _scalares(mocks_clearml["modelo"])
    assert escalares[("teste_holdout/demanda", "rmse")] == pytest.approx(
        0.843921759699341
    )
    assert escalares[("teste_holdout/demanda", "mae")] == pytest.approx(
        0.489515983176415
    )
    assert escalares[("teste_holdout/demanda", "r2")] == pytest.approx(
        0.8965845061549387
    )
    assert escalares[("teste_holdout/negocio", "uplift_pct")] == pytest.approx(
        3.6404107530739234
    )
    assert escalares[("teste_holdout/negocio", "lucro_politica")] == pytest.approx(
        162.12458420084633
    )
    assert escalares[("teste_holdout/negocio", "lucro_baseline")] == pytest.approx(
        156.42989353555586
    )
    assert escalares[("teste_holdout/negocio", "desconto_medio")] == pytest.approx(
        0.051077898550724636
    )
    assert escalares[
        ("teste_holdout/negocio", "pct_linhas_com_desconto")
    ] == pytest.approx(0.5287590579710145)


def test_modelo_nao_expoe_metrica_de_treino_ou_validacao(
    mocks_clearml, tmp_path
) -> None:
    """Só o holdout entra em MODELS → SCALARS; nada de validação/treino."""
    ct.log_final_model_to_clearml(
        _resultado(), model_path=_pkl(tmp_path), proveniencia=_PROVENIENCIA
    )

    titulos = {
        c.kwargs["title"] for c in mocks_clearml["modelo"].report_scalar.call_args_list
    }
    assert titulos == {"teste_holdout/demanda", "teste_holdout/negocio"}
    assert all(
        "validacao" not in titulo and "treino" not in titulo for titulo in titulos
    )

    series = {
        c.kwargs["series"] for c in mocks_clearml["modelo"].report_scalar.call_args_list
    }
    # Resumo enxuto: usa o valor de TESTE, não o de validação do mesmo candidato.
    valores_validacao = {c["validacao"]["rmse"] for c in _resultado()["candidatos"]}
    assert (
        _scalares(mocks_clearml["modelo"])[("teste_holdout/demanda", "rmse")]
        not in valores_validacao
    )
    assert "mae_ratio" not in series  # fora do resumo enxuto


def test_metadados_de_linhagem_e_holdout_no_modelo(mocks_clearml, tmp_path) -> None:
    """O modelo carrega versão do artefato, commit, seed e definição do holdout."""
    ct.log_final_model_to_clearml(
        _resultado(), model_path=_pkl(tmp_path), proveniencia=_PROVENIENCIA
    )

    metadados = _metadados(mocks_clearml["modelo"])
    assert metadados["alvo"] == "quantidade_vendida_dia"
    assert metadados["seed"] == "42"
    assert metadados["commit"] == "abc123"
    assert metadados["hash_dados"] == "f495cd37a2149bc6"
    assert metadados["versao_artefato"] == "RidgeCV:f495cd37a2149bc6"
    assert metadados["periodo_teste"] == "2025-10-01 → 2025-12-31"
    assert metadados["conjunto_avaliacao"].startswith("teste")
    assert "unidades" in metadados


def test_tags_marcam_o_campeao_ativo(mocks_clearml, tmp_path) -> None:
    """As tags permitem localizar o campeão ativo sem apagar histórico."""
    ct.log_final_model_to_clearml(
        _resultado(), model_path=_pkl(tmp_path), proveniencia=_PROVENIENCIA
    )

    _, kwargs = mocks_clearml["OutputModel"].call_args
    assert kwargs["name"] == "RidgeCV-f495cd37a2149bc6"
    assert "campeao" in kwargs["tags"]
    assert "alvo:quantidade_vendida_dia" in kwargs["tags"]
    assert "criterio:lucro_politica_validacao" in kwargs["tags"]
    assert "holdout:2025-10-01 → 2025-12-31" in kwargs["tags"]


def test_fluxo_nao_cria_outputmodel_duplicado(mocks_clearml, tmp_path) -> None:
    """Uma execução registra exatamente um OutputModel (append-only)."""
    pkl = _pkl(tmp_path)
    ct.log_final_model_to_clearml(
        _resultado(), caminhos=[pkl], model_path=pkl, proveniencia=_PROVENIENCIA
    )
    assert mocks_clearml["OutputModel"].call_count == 1


def test_artefato_ausente_nao_cria_modelo(mocks_clearml, tmp_path) -> None:
    """Sem o artefato aprovado não se cria modelo — mas a Task segue publicada."""
    task_id = ct.log_final_model_to_clearml(
        _resultado(),
        model_path=tmp_path / "inexistente.pkl",
        proveniencia=_PROVENIENCIA,
    )
    assert task_id == "task-123"
    assert mocks_clearml["OutputModel"].call_count == 0


def test_falha_de_logging_do_modelo_nao_quebra_o_treino(
    mocks_clearml, tmp_path
) -> None:
    """report_scalar/set_metadata quebrados não interrompem o pipeline (fail-open)."""
    modelo = mocks_clearml["modelo"]
    modelo.report_scalar.side_effect = RuntimeError("falha de rede")
    modelo.set_metadata.side_effect = RuntimeError("falha de rede")

    task_id = ct.log_final_model_to_clearml(
        _resultado(), model_path=_pkl(tmp_path), proveniencia=_PROVENIENCIA
    )
    assert task_id == "task-123"


def test_falha_ao_registrar_modelo_nao_quebra_o_treino(mocks_clearml, tmp_path) -> None:
    """Se o Model Registry falhar na criação, o treino continua."""
    mocks_clearml["OutputModel"].side_effect = RuntimeError("sem credenciais")

    task_id = ct.log_final_model_to_clearml(
        _resultado(), model_path=_pkl(tmp_path), proveniencia=_PROVENIENCIA
    )
    assert task_id == "task-123"


def test_clearml_indisponivel_devolve_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Sem credenciais ClearML, o gancho avisa e devolve ``None`` (nunca levanta)."""
    task_cls = mock.MagicMock()
    task_cls.init.side_effect = RuntimeError("sem clearml.conf")
    monkeypatch.setattr("clearml.Task", task_cls)
    output_model_cls = mock.MagicMock()
    monkeypatch.setattr("clearml.OutputModel", output_model_cls)

    with pytest.warns(UserWarning):
        assert (
            ct.log_final_model_to_clearml(
                _resultado(), model_path=_pkl(tmp_path), proveniencia=_PROVENIENCIA
            )
            is None
        )
    assert output_model_cls.call_count == 0
