"""Leitura confiável do JSON que uma IA imprime no meio de texto livre.

Regra única: só vale o que tem o formato esperado (lista de objetos, objeto com os
campos pedidos). Nunca "o maior pedaço que parece JSON": formato errado dá erro
claro em vez de seguir adiante em silêncio.
"""

import json

_decodificador = json.JSONDecoder()
_decodificador_solto = json.JSONDecoder(strict=False)


def _candidatos(
    texto: str, abertura: str, tipo: type, campos: tuple[str, ...], estrito: bool = True
):
    """Gera os valores válidos de `tipo` achados no texto.

    Um valor válido não deixa os de dentro dele concorrer. Uma lista que lê como
    JSON mas é inválida é pulada inteira (nada de dentro dela vale); um objeto
    inválido ainda deixa achar o que tem dentro (ex.: {"resposta": {...}}).
    """
    posicao = 0
    while True:
        posicao = texto.find(abertura, posicao)
        if posicao == -1:
            return
        try:
            decodificador = _decodificador if estrito else _decodificador_solto
            valor, fim = decodificador.raw_decode(texto, posicao)
        except json.JSONDecodeError:
            posicao += 1
            continue
        if _valido(valor, tipo, campos):
            yield valor
            posicao = fim
        elif isinstance(valor, list):
            posicao = fim
        else:
            posicao += 1


def _valido(valor, tipo: type, campos: tuple[str, ...]) -> bool:
    if not isinstance(valor, tipo) or not valor:
        return False
    itens = valor if tipo is list else [valor]
    return all(isinstance(i, dict) and set(campos) <= i.keys() for i in itens)


def _exigidos(campos: tuple[str, ...]) -> str:
    return f" com os campos: {', '.join(campos)}" if campos else ""


def extrair_lista_de_objetos(
    texto: str, campos: tuple[str, ...] = (), estrito: bool = True
) -> list[dict]:
    """Maior lista não vazia em que todo item é objeto com todos os `campos`.

    `estrito=False` aceita quebra de linha solta dentro de um texto (o Gemini faz isso).
    """
    melhor: list[dict] = []
    for valor in _candidatos(texto, "[", list, campos, estrito):
        if len(valor) > len(melhor):
            melhor = valor
    if not melhor:
        raise ValueError(
            "nenhuma lista de objetos JSON encontrada na saída do agy"
            + _exigidos(campos)
        )
    return melhor


def extrair_objeto(
    texto: str, campos: tuple[str, ...] = (), estrito: bool = True
) -> dict:
    """Objeto não vazio com todos os `campos`; vence o que tem mais chaves."""
    melhor: dict = {}
    for valor in _candidatos(texto, "{", dict, campos, estrito):
        if len(valor) > len(melhor):
            melhor = valor
    if not melhor:
        raise ValueError(
            "nenhum objeto JSON encontrado na saída do agy" + _exigidos(campos)
        )
    return melhor
