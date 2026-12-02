"""
Agente nadador em um labirinto aquatico - Q-learning (tabular), sem bibliotecas de IA.

Legenda do mapa:
  #  parede
  ~  agua calma      (custo -1)
  >  correnteza      (custo -1, empurra o agente 1 casa para a direita)
  O  redemoinho      (-50, fim do episodio)
  S  inicio
  G  objetivo        (+100, fim do episodio)
"""
import random

MAPA = [
    "##############",
    "#S~~~#~~~~~~O#",
    "#~##~#~####~~#",
    "#~#~~~~#~~>>~#",
    "#~#~####~#~#~#",
    "#~~~O~~~~#~~~#",
    "#~####~###~###",
    "#~~~~~~~O~~~G#",
    "##############",
]

ACOES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # cima, baixo, esquerda, direita
SETAS = ["^", "v", "<", ">"]

ALPHA = 0.1      # taxa de aprendizado
GAMMA = 0.95     # fator de desconto
EPS_INI, EPS_FIM = 1.0, 0.05
EPISODIOS = 5000
MAX_PASSOS = 300


class Labirinto:
    def __init__(self, mapa):
        self.mapa = mapa
        self.lin, self.col = len(mapa), len(mapa[0])
        for i, linha in enumerate(mapa):
            for j, c in enumerate(linha):
                if c == "S":
                    self.inicio = (i, j)
                if c == "G":
                    self.fim = (i, j)

    def reset(self):
        self.pos = self.inicio
        return self.pos

    def passo(self, a):
        """Retorna (novo_estado, recompensa, terminou)."""
        di, dj = ACOES[a]
        i, j = self.pos[0] + di, self.pos[1] + dj
        if self.mapa[i][j] == "#":           # bateu na parede: fica parado
            return self.pos, -5, False
        # correnteza empurra para a direita
        if self.mapa[i][j] == ">" and self.mapa[i][j + 1] != "#":
            j += 1
        self.pos = (i, j)
        c = self.mapa[i][j]
        if c == "G":
            return self.pos, 100, True
        if c == "O":
            return self.pos, -50, True
        return self.pos, -1, False


def escolher_acao(Q, s, eps):
    if random.random() < eps:
        return random.randrange(4)
    valores = Q[s]
    melhor = max(valores)
    return random.choice([a for a, v in enumerate(valores) if v == melhor])


def treinar(env):
    Q = {(i, j): [0.0] * 4 for i in range(env.lin) for j in range(env.col)}
    historico = []
    for ep in range(EPISODIOS):
        eps = max(EPS_FIM, EPS_INI - ep / (EPISODIOS * 0.7))
        s, total = env.reset(), 0
        for _ in range(MAX_PASSOS):
            a = escolher_acao(Q, s, eps)
            s2, r, fim = env.passo(a)
            alvo = r if fim else r + GAMMA * max(Q[s2])
            Q[s][a] += ALPHA * (alvo - Q[s][a])      # equacao de Bellman
            s, total = s2, total + r
            if fim:
                break
        historico.append(total)
    return Q, historico


def mostrar_politica(env, Q):
    for i in range(env.lin):
        linha = ""
        for j in range(env.col):
            c = env.mapa[i][j]
            if c in "#SGO":
                linha += c
            else:
                v = Q[(i, j)]
                linha += SETAS[v.index(max(v))]
        print(linha)


def executar_guloso(env, Q):
    s, caminho = env.reset(), []
    for _ in range(MAX_PASSOS):
        a = max(range(4), key=lambda k: Q[s][k])
        s, r, fim = env.passo(a)
        caminho.append(s)
        if fim:
            return caminho, r > 0
    return caminho, False


if __name__ == "__main__":
    random.seed(42)
    env = Labirinto(MAPA)
    Q, hist = treinar(env)

    print("Recompensa media por bloco de 500 episodios:")
    for k in range(0, EPISODIOS, 500):
        bloco = hist[k:k + 500]
        print(f"  ep {k:4d}-{k + 499:4d}: {sum(bloco) / len(bloco):8.1f}")

    print("\nPolitica aprendida (seta = melhor acao em cada casa):")
    mostrar_politica(env, Q)

    caminho, ok = executar_guloso(env, Q)
    print(f"\nChegou ao objetivo: {ok} | passos: {len(caminho)}")
