# MACA: Monitoramento Afetivo-Cognitivo Adaptativo

Framework computacional preliminar para inferência de estados afetivo-epistêmicos (confusão, tédio, sonolência e surpresa) em ambientes de aprendizagem, a partir de uma webcam convencional. Desenvolvido como projeto de Iniciação Científica no IFSP, Campus Cubatão.

> **Status:** protótipo de pesquisa. Os resultados são técnicos e preliminares. O sistema **não foi validado com participantes independentes** e não deve ser usado para avaliar estudantes.

## Sumário

- [Visão geral](#visão-geral)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Requisitos](#requisitos)
- [Instalação](#instalação)
- [Como usar](#como-usar)
- [Arquivos gerados](#arquivos-gerados)
- [Pipeline](#pipeline)
- [Regras de inferência](#regras-de-inferência)
- [Ambiente de testes (sandbox)](#ambiente-de-testes-sandbox)
- [Comparação com gabarito](#comparação-com-gabarito)
- [Limitações conhecidas](#limitações-conhecidas)
- [Privacidade e dados](#privacidade-e-dados)
- [Licença](#licença)
- [Autoria](#autoria)

## Visão geral

O sistema captura vídeo da webcam, extrai marcos faciais, corporais e das mãos com o MediaPipe Holistic e aplica regras heurísticas baseadas nas Unidades de Ação (AUs) do Facial Action Coding System (FACS). A inferência é feita sobre desvios em relação a um **Ponto Zero**, isto é, o rosto neutro de cada participante, obtido por calibração no início da sessão. Os desvios são suavizados por média móvel de 15 quadros.

Principais características:

- **Calibração individual** (Ponto Zero), com mediana dos quadros neutros e persistência em JSON.
- **Normalização geométrica** pela largura do rosto, o que independe da distância até a câmera.
- **Regras interpretáveis:** cada decisão pode ser explicada pela medida facial e pela AU correspondente.
- **Ambiente de testes (sandbox)** que processa um vídeo fixo, para que variações nos resultados sejam atribuídas ao código.
- **Persistência de sessão:** CSV compatível com Excel, vídeo MP4 com as marcações e extração periódica de quadros.

O projeto **não** realiza, nesta versão:

- inferência a partir da pose corporal (os ombros são só registrados e exibidos);
- estimativa da direção do olhar (as coordenadas da íris são gravadas, sem inferência);
- fallback para oclusão, estimativa de incerteza por entropia ou matriz de dissonância multimodal.

## Estrutura do repositório

```
projeto/
├── README.md
├── requirements.txt
├── .gitignore
├── codigo/
│   ├── main.py              # coleta em tempo real pela webcam
│   ├── teste.py             # processamento de vídeo fixo (sandbox)
│   ├── visual.py            # desenho dos painéis, do rosto e regras de emoção
│   ├── calculos.py          # marcos, normalização geométrica, head pose
│   ├── dados.py             # criação e escrita de CSV e JSON
│   ├── extrator.py          # extração de quadros do vídeo gravado
│   └── analise/
│       └── comparar_gabarito.py   # compara a saída do sistema com um gabarito manual
├── dados/                   # (não versionado) sessões reais
└── pasta_teste/             # (não versionado) vídeo de teste, CSVs e gabaritos
```

As pastas `dados/` e `pasta_teste/` são criadas ou usadas em tempo de execução e **não fazem parte do repositório**, por conterem imagens e dados de participantes ou dados de teste.

## Requisitos

- Python **3.13.9** (versão usada no desenvolvimento).
- MediaPipe **0.10.9**. Versões mais recentes removem a API `mp.solutions`, usada pelo projeto, e o código deixa de funcionar.
- OpenCV **4.13.0.92**.
- Webcam (para `main.py`) ou um arquivo de vídeo (para `teste.py`).
- Sistema operacional: testado em Windows 11. O `main.py` usa o backend `cv2.CAP_DSHOW`, que é específico do Windows.

Hardware usado nos testes: Intel Core i5-12450H, 8 GB de RAM, gráficos integrados, sem GPU dedicada. Nessa configuração, a taxa de processamento foi de cerca de 10 quadros por segundo.

## Instalação

Windows (PowerShell ou cmd):

```bash
cd C:\IC2026
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Verifique a instalação:

```bash
python -c "import mediapipe as mp; print(mp.__version__, hasattr(mp, 'solutions'))"
```

A saída deve ser `0.10.9 True`. Se aparecer `False`, a versão do MediaPipe está incorreta.

## Como usar

### 1. Coleta em tempo real (`main.py`)

```bash
cd codigo
python main.py
```

1. Digite o identificador do aluno (por exemplo, `aluno_01`).
2. Se já existir um perfil salvo, escolha `S` para reutilizá-lo ou `N` para recalibrar.
3. Durante os **10 segundos** de calibração, o participante deve manter expressão neutra.
4. A sessão começa após a calibração. Pressione `q` na janela para encerrar.
5. Ao final, o programa extrai um quadro a cada 10 do vídeo gravado.

### 2. Processamento de vídeo fixo (`teste.py`)

Coloque o vídeo em `pasta_teste/video_teste.mp4` e rode:

```bash
cd codigo
python teste.py
```

- A calibração usa os **3 primeiros segundos** do vídeo.
- O perfil fica atrelado ao vídeo, pelo nome e pelo tamanho do arquivo. Se o vídeo mudar, a calibração é refeita automaticamente.
- Defina a variável `RODADA` no topo do arquivo para identificar cada versão das regras. O CSV e o resumo recebem esse nome.
- Com `RODAR_RAPIDO = True`, o processamento não espera o tempo real do vídeo. Os dados gerados são os mesmos.

### 3. Comparação com gabarito (`analise/comparar_gabarito.py`)

Coloque na mesma pasta do script o CSV de resultado (`resultado_<RODADA>.csv`) e o gabarito (`gabarito_teste.csv`), e rode:

```bash
cd codigo/analise
python comparar_gabarito.py
```

## Arquivos gerados

| Arquivo | Onde | Conteúdo |
|---|---|---|
| `perfil_<aluno>.json` (coleta) | `dados/json/` | Valores neutros da calibração |
| `perfil_teste.json` (sandbox) | `pasta_teste/` | Valores neutros e tamanho do vídeo de origem |
| `dados_<aluno>_<data>.csv` | `dados/csv/<aluno>/` | Uma linha por quadro: marcos, razões, ângulos da cabeça |
| `sessao_<aluno>_<data>.mp4` | `dados/videos/<aluno>/` | Vídeo com as marcações (1 quadro a cada 2 é gravado) |
| `frame_XXXXXX.jpg` | `dados/frames/<aluno>/sessao_<data>/` | Um quadro a cada 10, para validação posterior |
| `resultado_<RODADA>.csv` | `pasta_teste/` | Saída do sandbox, uma linha por quadro |
| `resumo_<RODADA>.txt` | `pasta_teste/` | Distribuição de estados por quadro, tempo de processamento |

O CSV usa `;` como separador e vírgula como separador decimal, para abrir corretamente no Excel em português.

## Pipeline

1. **Aquisição.** Captura do quadro, conversão de cor e processamento pelo MediaPipe Holistic com `refine_face_landmarks=True`. São obtidos 478 marcos faciais (468 de malha e 10 da íris), 33 marcos de pose e os marcos das mãos.
2. **Pré-processamento e calibração.** Razões geométricas normalizadas pela distância entre os marcos laterais do rosto (234 e 454). Ao final da calibração, o neutro é a mediana dos quadros coletados.
3. **Modelagem temporal.** Desvios em relação ao neutro são armazenados em buffers de 15 quadros (`collections.deque`), e as regras usam a média.
4. **Inferência.** Regras heurísticas aplicadas a cada quadro (ver próxima seção).
5. **Persistência.** CSV, JSON, vídeo MP4 e quadros amostrados.

A orientação da cabeça é estimada com `cv2.solvePnP` (método iterativo) a partir de seis pontos faciais e um modelo craniano genérico. Apenas o *yaw* entra na inferência.

## Regras de inferência

Os desvios são médias de 15 quadros, em relação ao neutro.

| Estado | Condição | Observação |
|---|---|---|
| Surpresa | sobrancelha > 0,015 **e** olho > 0,005 **e** boca > 0,05, sem sorriso | AU 1+2+5 com AU 26/27. Suprime sono e tédio |
| Sonolência (olho) | olho < −0,015, sem sorriso, sem surpresa | AU 41/43. Saturação em −0,115 |
| Sonolência (bocejo) | boca > 0,05, sem sorriso, olho não abrindo | AU 26/27. Confiança fixa de 0,8 |
| Tédio (boca) | 0,015 < boca ≤ 0,05, sem sorriso | AU 25/26 (suspiro) |
| Tédio (olho) | −0,015 ≤ olho < −0,005, sem surpresa | AU 41/42 (pálpebra pesada) |
| Confusão | sobrancelha < −0,01, sem surpresa | AU 4. Atenuada linearmente por \|yaw\| entre 10° e 30° |

Sorriso é aproximado pela largura da boca (desvio > 0,03). A emoção dominante é a de maior confiança acima de 20%. Caso contrário, o resultado é `neutro`.

Os limiares foram definidos **manualmente** a partir de um vídeo de teste. Não foram validados com dados independentes.

## Ambiente de testes (sandbox)

O `teste.py` processa um vídeo pré-gravado em vez da webcam. Como a entrada é fixa, qualquer diferença entre execuções vem do código. O ambiente é usado para comparar versões das regras.

Ao alterar regras, use uma nova `RODADA` e compare os `resumo_*.txt`. Não ajuste limiares olhando o mesmo vídeo que será usado para avaliação, porque isso gera resultados otimistas.

## Comparação com gabarito

`comparar_gabarito.py` lê o `resultado_<RODADA>.csv` e o `gabarito_teste.csv` (uma emoção por intervalo de tempo) e calcula, por estado:

- **acertos:** sistema e gabarito concordam;
- **falsos positivos:** o sistema indicou o estado e o gabarito não;
- **omissões:** o gabarito indicou o estado e o sistema não.

Para alinhar os intervalos, o script usa a emoção mais frequente do sistema em cada intervalo do gabarito. Ele recalcula a inferência a partir do CSV, usando a mesma lógica de `visual.exibir_desvios`. **Ao mudar as regras em `visual.py`, atualize também a função `regras_facs` do script.**

## Limitações conhecidas

- **Validação:** não há validação com participantes independentes, expressões espontâneas, nem anotação por especialistas.
- **Limiares:** definidos manualmente em um único vídeo, com risco de ajuste excessivo.
- **Surpresa:** a regra exige abertura da boca, por isso surpresa sem essa abertura não é detectada.
- **Sonolência:** é medida pela abertura vertical do olho, que também muda com sorriso e com a expressão de olhos semicerrados.
- **Sobrancelha:** a medida usa a pálpebra como referência, então o fechamento do olho também altera o sinal.
- **Orientação da cabeça:** pitch e roll têm descontinuidades próximas de ±180°. A visualização aplica um deslocamento, mas os valores brutos são gravados.
- **Calibração:** pode variar entre gravações da mesma pessoa, com diferença maior que o limiar da regra de confusão.
- **Desempenho:** cerca de 10 quadros por segundo em hardware sem GPU dedicada. Latência e FPS não foram medidos de forma sistemática.
- **Iluminação:** sensibilidade do MediaPipe a variações de luz.

## Privacidade e dados

- Não versione vídeos, imagens, CSVs de sessões reais nem perfis de calibração. Esses arquivos contêm dados biométricos de participantes. O `.gitignore` já exclui essas pastas.
- Pesquisas com participantes humanos exigem aprovação do Comitê de Ética em Pesquisa e atenção à LGPD. Os dados do projeto atual foram produzidos pelo próprio autor.

## Licença

[Definir a licença antes de publicar. Verifique se o projeto foi aprovado com licença MIT, como previsto no plano original.]

## Autoria

- **Bianca Fonseca Dantas Ribeiro**, graduanda em Tecnologia em Análise e Desenvolvimento de Sistemas, IFSP Campus Cubatão. Pesquisadora voluntária PIVICT.
- **Nelson Nascimento Júnior**, orientador, IFSP Campus Cubatão.

Artigo relacionado: *Framework para Inferência de Estados Afetivo-Epistêmicos em Ambientes de Aprendizagem: Desenvolvimento e Teste Preliminar*, 17º CONICT 2026.
