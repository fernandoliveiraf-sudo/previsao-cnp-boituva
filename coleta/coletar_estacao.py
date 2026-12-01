"""
coleta/coletar_estacao.py - leitura atual da estacao meteorologica automatica do
CNP (Prefeitura de Boituva + Centro Paula Souza; dados do Klimadata,
https://klimadata.com/pws/boituva) para a pagina, pelo GitHub Actions.

Grava so dados/agora.json no branch "estacao-cnp" deste repositorio: a ultima
leitura (vento, rajada, direcao, temperatura, orvalho, umidade, chuva e a base
de nuvem estimada), que a pagina le pelo raw.githubusercontent.com.

A serie historica da estacao NAO e guardada aqui. Desde 01/12/2026 o uso dos
dados segue os termos do Klimadata: citar "Dados: Klimadata" e nao republicar a
serie (modelos, graficos e agregados podem). Quem quiser a serie deve pedir ao
Klimadata. Os CSVs de 5/10 min e por hora que este branch guardava ate entao
sao apagados na primeira execucao desta versao.

Fonte: API publica do Klimadata (https://klimadata.com/pub/estacoes/boituva/...):
"agora" (a ultima leitura) e serie?periodo=dia (blocos de 10 min das ultimas
24 h, so para a rajada maxima e a chuva dos ultimos 30 min). Vento e rajada vem
em m/s; chuva em mm no bloco. So biblioteca padrao (roda no Python do runner).

Uso:  python coleta/coletar_estacao.py <diretorio do branch de dados>
"""
from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

URL = "https://klimadata.com/pub/estacoes/boituva/{}"
# (campo da API, coluna, fator) - so o que a leitura atual usa da serie do dia
CAMPOS = [("rajada", "rajada_kmh", 3.6), ("chuva", "chuva", 1)]
PONTOS = ["N", "NNE", "NE", "ENE", "L", "ESE", "SE", "SSE", "S", "SSO", "SO", "OSO", "O", "ONO", "NO", "NNO"]
SERIE_ANTIGA = ["cnp_5min_*.csv", "cnp_horario.csv"]     # nao republicar a serie (termos do Klimadata)


def baixar(caminho: str):
    req = urllib.request.Request(URL.format(caminho), headers={"User-Agent": "TCC-previsao-CNP (leitura atual)",
                                                               "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)


def iso(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")


def _num(v) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def serie_dia() -> tuple[list[int], dict[str, list], int]:
    """(carimbos da API em ms, {coluna: valores ja convertidos}, intervalo em s) das ultimas 24 h."""
    j = baixar("serie?periodo=dia")
    t = [int(x) * 1000 for x in j["t"]]
    cols = {}
    for campo, col, fator in CAMPOS:
        v = j.get(campo)
        if isinstance(v, list) and len(v) == len(t):
            cols[col] = [None if (x := _num(a)) is None else round(x * fator, 3) for a in v]
    return t, cols, int(j.get("intervalo_s") or 0)


def leitura_atual() -> dict:
    """A ultima leitura da estacao do CNP, para a pagina: vento, rajada e direcao (de onde vem),
    temperatura, orvalho e umidade da leitura atual (agora); rajada maxima e chuva dos ultimos
    30 min pelos blocos de 10 min; e a base de nuvem estimada pelo afastamento temperatura -
    orvalho (125 m por grau, a mesma conta da segunda etapa do Agora; so vale para nuvem de
    conveccao)."""
    c = baixar("agora")
    ts = datetime.fromisoformat(str(c["ultima_leitura"]).replace("Z", "+00:00"))
    ts_ms = ts.timestamp() * 1000
    t, td = _num(c.get("temperatura")), _num(c.get("ponto_orvalho"))
    vento, raj, dirg = _num(c.get("vento")), _num(c.get("rajada")), _num(c.get("direcao"))
    vento = None if vento is None else round(vento * 3.6, 1)
    raj = None if raj is None else round(raj * 3.6, 1)
    out = {"status": "ok" if c.get("no_ar", True) else "fora_do_ar", "ts_utc": iso(ts_ms),
           "fonte": "estacao automatica do CNP. Dados: Klimadata",
           "vento_kmh": vento, "rajada_kmh": raj,
           "direcao_graus": None if dirg is None or not vento else dirg,
           "direcao_txt": None if dirg is None or not vento else PONTOS[int((dirg % 360) / 22.5 + 0.5) % 16],
           "temp_c": t, "orvalho_c": td, "umidade": _num(c.get("umidade")), "chuva_mmh": None,
           "base_estimada_m": None if t is None or td is None else round(max(0.0, 125 * (t - td)) / 10) * 10}
    try:                                    # rajada maxima e chuva dos ultimos 30 min (blocos de 10 min)
        tt, cols, passo = serie_dia()
        fins = [ms + (passo - 300) * 1000 for ms in tt]
        sel = [i for i, f in enumerate(fins) if f > ts_ms - 30 * 60 * 1000]
        rajs = [cols["rajada_kmh"][i] for i in sel if cols.get("rajada_kmh") and cols["rajada_kmh"][i] is not None]
        if raj is not None:
            rajs.append(raj)
        chv = [cols["chuva"][i] for i in sel if cols.get("chuva") and cols["chuva"][i] is not None]
        out["rajada_max_30_kmh"] = round(max(rajs), 1) if rajs else None
        out["choveu_30min"] = bool(chv and max(chv) > 0)
        if chv and sel:
            ult = cols["chuva"][sel[-1]]
            out["chuva_mmh"] = None if ult is None else round(ult * 3600 / passo, 1)
    except Exception:  # noqa: BLE001 - so a leitura atual
        out["rajada_max_30_kmh"], out["choveu_30min"] = None, None
    return out


def main():
    base = Path(sys.argv[1] if len(sys.argv) > 1 else ".") / "dados"
    base.mkdir(parents=True, exist_ok=True)
    apagados = [a for padrao in SERIE_ANTIGA for a in base.glob(padrao)]
    for a in apagados:
        a.unlink()
    if apagados:
        print(f"serie antiga apagada (termos do Klimadata): {', '.join(a.name for a in apagados)}")
    try:
        leitura = leitura_atual()
    except Exception as e:  # noqa: BLE001
        print(f"agora.json nao gravado: {type(e).__name__}: {e}")
        sys.exit(1)                     # nada gravado: a execucao aparece como falha no GitHub
    (base / "agora.json").write_text(json.dumps(leitura, ensure_ascii=False), encoding="utf-8")
    print(f"agora.json: {leitura['ts_utc']} vento {leitura['vento_kmh']} km/h rajada30 {leitura['rajada_max_30_kmh']}")


if __name__ == "__main__":
    main()
