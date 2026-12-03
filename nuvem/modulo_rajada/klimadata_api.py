"""
modulo_rajada/klimadata_api.py - cliente da API academica do Klimadata (v2).

Observacoes de 5 min das estacoes do plano (boituva = CNP, itu, tatui), desde
set/2025. Documentacao: https://docs.klimadata.com (copia em dados/klimadata_api/).

  - Base https://api.klimadata.com/v2; chave em Authorization: Bearer.
  - A chave fica so na variavel de ambiente KLIMADATA_KEY do Windows (usuario).
    Nunca em codigo, git, pagina ou repositorio publico.
  - time = INICIO do bloco de 5 min, em UTC. Vento e rajada em m/s (rajada =
    maximo do bloco), direcao = media vetorial (de onde vem), chuva em mm no bloco.
  - Ate 31 dias por chamada; o campo "next" leva a janela seguinte.
  - Cota de 5000 requisicoes por dia UTC; /v2/usage nao conta.

TERMOS: a serie recebida pela chave e de uso proprio e NAO pode ser republicada
(repositorio publico, site, planilha compartilhada). Derivados (modelos,
previsoes, graficos, agregados) podem, com "Dados: Klimadata" e link para
klimadata.com. Por isso a serie fica em dados/klimadata_api/, que esta no
.gitignore.

Uso:
    python modulo_rajada/klimadata_api.py baixar      # historico das 3 estacoes, incremental
    python modulo_rajada/klimadata_api.py uso         # cota do dia
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
import caminhos as C  # noqa: E402

BASE = "https://api.klimadata.com"
PASTA = C.DADOS / "klimadata_api"
ESTACOES = ["boituva", "itu", "tatui"]
JANELA = pd.Timedelta(days=31)
COLUNAS = ["temperature", "humidity", "dew_point", "pressure", "qnh", "wind_speed", "wind_gust",
           "wind_direction", "precipitation", "solar_radiation", "uv_index"]


def chave() -> str:
    k = os.environ.get("KLIMADATA_KEY") or os.environ.get("KLIMADATA_API_KEY")
    if not k and sys.platform == "win32":          # gravada depois de abrir o terminal
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as reg:
                k = winreg.QueryValueEx(reg, "KLIMADATA_KEY")[0]
        except OSError:
            k = None
    k = (k or "").strip()             # o secret do GitHub veio com espaco/quebra de linha (03/12/2026)
    if not k:
        raise RuntimeError("defina KLIMADATA_KEY com a chave da API do Klimadata")
    return k


def sem_chave(texto: str) -> str:
    """Tira de uma mensagem qualquer pedaco de chave (kd_...) ou de cabecalho Authorization.
    Em 03/12/2026 uma mensagem de erro do requests (InvalidHeader) trazia o cabecalho inteiro."""
    import re  # noqa: PLC0415
    texto = re.sub(r"Bearer\s+\S*", "Bearer ***", str(texto))
    return re.sub(r"kd_[A-Za-z0-9_\-]*", "kd_***", texto)


_sessao: requests.Session | None = None


def _get(caminho: str, **params) -> dict:
    global _sessao
    if _sessao is None:
        _sessao = requests.Session()
        _sessao.headers.update({"Authorization": f"Bearer {chave()}", "User-Agent": "TCC-previsao-CNP"})
    for tentativa in range(6):
        r = _sessao.get(BASE + caminho, params=params, timeout=90)
        if r.status_code == 429:
            espera = int(r.headers.get("Retry-After", "1"))
            if r.json().get("code") == "QUOTA_EXCEEDED":
                raise RuntimeError(f"cota do dia esgotada; reinicia em {espera} s")
            time.sleep(espera)
            continue
        if r.status_code == 503:
            time.sleep(2 ** tentativa)
            continue
        if r.status_code >= 400:
            try:
                e = r.json()
                raise RuntimeError(f"{r.status_code} {e.get('code')}: {e.get('detail')} (request_id {e.get('request_id')})")
            except ValueError:
                r.raise_for_status()
        return r.json()
    raise RuntimeError(f"sem resposta de {caminho}")


def uso() -> dict:
    return _get("/v2/usage")


def estacoes() -> list[dict]:
    return _get("/v2/stations")["stations"]


def observacoes(estacao: str, inicio: pd.Timestamp, fim: pd.Timestamp) -> pd.DataFrame:
    """Blocos de 5 min de [inicio, fim), seguindo 'next' em janelas de ate 31 dias."""
    partes = []
    a = pd.Timestamp(inicio).tz_convert("UTC")
    fim = pd.Timestamp(fim).tz_convert("UTC")
    while a < fim:
        b = min(a + JANELA, fim)
        caminho, params = f"/v2/stations/{estacao}/observations", {"start": a.isoformat(), "end": b.isoformat()}
        while caminho:
            j = _get(caminho, **params)
            if j["observations"]:
                partes.append(pd.DataFrame(j["observations"]))
            caminho, params = j.get("next"), {}
            if caminho and caminho.startswith("/v2/") is False:
                caminho = "/" + caminho.lstrip("/")
        a = b
    if not partes:
        return pd.DataFrame(columns=["time", *COLUNAS])
    df = pd.concat(partes, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)


def para_convencao(a: pd.DataFrame) -> pd.DataFrame:
    """Observacoes da API -> colunas e unidades da coleta propria (estacao_cnp.COLUNAS).
    ts = time da API: na conferencia de 03/12/2026 os valores casaram com o registro
    antigo de mesmo carimbo (fim do intervalo), entao time e tratado como fim do bloco -
    o lado seguro, que nunca usa uma leitura antes de ela existir."""
    return pd.DataFrame({
        "ts": pd.to_datetime(a["time"], utc=True),
        "vento_kmh": a["wind_speed"] * 3.6, "rajada_kmh": a["wind_gust"] * 3.6,
        "temp_c": a["temperature"], "orvalho_c": a["dew_point"], "umidade": a["humidity"],
        "chuva_mmh": a["precipitation"] * 12, "radiacao_wm2": a["solar_radiation"],
        "pressao_hpa": a["pressure"], "qnh_hpa": a["qnh"], "uv": a["uv_index"], "direcao": a["wind_direction"],
    }).sort_values("ts").reset_index(drop=True)


def recente(estacao: str = "boituva", horas: float = 3) -> pd.DataFrame:
    """As ultimas horas da estacao, ao vivo, na convencao da coleta propria (1 requisicao)."""
    agora = pd.Timestamp.now(tz="UTC").ceil("5min")
    return para_convencao(observacoes(estacao, agora - pd.Timedelta(hours=horas), agora))


def tem_chave() -> bool:
    try:
        return bool(chave())
    except Exception:  # noqa: BLE001
        return False


def arquivo(estacao: str) -> Path:
    return PASTA / f"obs_{estacao}.parquet"


def carregar(estacao: str) -> pd.DataFrame:
    return pd.read_parquet(arquivo(estacao))


def baixar(estacao: str, refazer_dias: int = 2) -> tuple[int, pd.Timestamp, pd.Timestamp]:
    """Baixa o que falta (e refaz os ultimos dias, que podem ser provisorios). Devolve (linhas, inicio, fim)."""
    PASTA.mkdir(parents=True, exist_ok=True)
    arq = arquivo(estacao)
    agora = pd.Timestamp.now(tz="UTC").floor("5min")
    if arq.exists():
        velho = pd.read_parquet(arq)
        inicio = velho.time.max() - pd.Timedelta(days=refazer_dias)
    else:
        velho = None
        info = next(e for e in estacoes() if e["id"] == estacao)
        inicio = pd.Timestamp(info["data_start"]).floor("D")
    novo = observacoes(estacao, inicio, agora)
    tudo = novo if velho is None else pd.concat([velho, novo], ignore_index=True)
    tudo = tudo.drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)
    tudo.to_parquet(arq, index=False)
    return len(tudo), tudo.time.min(), tudo.time.max()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "uso"
    if cmd == "baixar":
        for e in ESTACOES:
            t0 = time.time()
            n, a, b = baixar(e)
            print(f"{e}: {n} blocos, {a:%d/%m/%Y %H:%M} a {b:%d/%m/%Y %H:%M} UTC ({time.time() - t0:.0f} s)", flush=True)
    print(uso())
