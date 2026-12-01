# Classificação do Nível de Torra de Grãos de Café

Projeto Final da disciplina de **Processamento de Imagens** — classificação de imagens de grãos de café em 4 níveis de torra (`Dark`, `Green`, `Light`, `Medium`) usando as duas abordagens propostas: **abordagem clássica** (extração de características + classificador) e **CNN pré-treinada com fine-tuning**.

## Aluno

- João Victor da Cruz Silvestre | 2144263

## Links

- **Repositório (código):** [Github](https://github.com/JnetSilvestre/proj_ProcessamentoDeImagens.git)
- **Vídeo de apresentação:** [Drive](https://drive.google.com/drive/folders/1fCPIqTtYfw5urbkWpO1uxMGqnLka_IIP?usp=sharing)
- **Dataset:** [Coffee Bean Dataset (Resized 224 x 224) — Kaggle](https://www.kaggle.com/datasets/gpiosenka/coffee-bean-dataset-resized-224-x-224)

## Dataset

Coffee Bean Dataset (224x224), com 4 classes balanceadas:

| Conjunto | Dark | Green | Light | Medium | Total |
|----------|-----:|------:|------:|-------:|------:|
| Treino   | 300  | 300   | 300   | 300    | 1200  |
| Teste    | 100  | 100   | 100   | 100    | 400   |

O dataset **não** está no repositório: os notebooks baixam ele automaticamente do Kaggle com o `kagglehub`.

## Abordagens utilizadas

### 1. Abordagem clássica — Gabor + Momentos de Cor + SVM (`01_abordagem_classica.ipynb`)

- **Extração de características (42 por imagem):**
  - **Banco de filtros de Gabor** — 12 filtros (4 orientações: 0°, 45°, 90°, 135° × 3 comprimentos de onda: 4, 8 e 16 px). Para cada filtro é calculada a magnitude da resposta complexa (parte real + imaginária) e extraídas a média e o desvio padrão → **24 características de textura**.
  - **Momentos de cor** — média, desvio padrão e assimetria (skewness) de cada canal nos espaços **HSV** e **L\*a\*b\*** → **18 características de cor**.
- **Classificador:** SVM com kernel RBF, com normalização (`StandardScaler`) e escolha de `C` e `gamma` por `GridSearchCV` (validação cruzada estratificada de 5 folds no treino).
- Também é feita uma comparação usando só Gabor, só cor e os dois juntos.

### 2. CNN pré-treinada com fine-tuning — EfficientNetV2-B0 (`02_cnn_finetuning.ipynb`)

- **Modelo base:** EfficientNetV2-B0 pré-treinada na ImageNet (`include_top=False`).
- **Camadas removidas/adicionadas:** o classificador original (1000 classes) foi removido e no lugar foi adicionado: aumento de dados (flip, rotação e zoom) → `GlobalAveragePooling2D` → `BatchNormalization` → `Dropout(0.3)` → `Dense(256, relu)` → `Dropout(0.3)` → `Dense(4, softmax)`.
- **Treino em duas fases:**
  1. Base congelada, treinando só o topo novo — Adam, `lr = 1e-3`, até 10 épocas.
  2. Fine-tuning: descongela as últimas 40 camadas da base (mantendo as `BatchNormalization` congeladas) — Adam, `lr = 1e-5`, até 15 épocas, com `EarlyStopping` e `ReduceLROnPlateau`.
- 20% do treino é usado como validação; o conjunto de teste só é usado na avaliação final.

## Resultados (conjunto de teste — 400 imagens)

| Abordagem | Acurácia | Precisão (macro) | Recall (macro) | F1-score (macro) |
|-----------|---------:|-----------------:|---------------:|-----------------:|
| Gabor + Momentos de cor + SVM | **100,00%** | 1,0000 | 1,0000 | 1,0000 |
| EfficientNetV2-B0 (fine-tuning) | **99,00%** | 0,9904 | 0,9900 | 0,9900 |

Comparação dos grupos de características na abordagem clássica:

| Características | Acurácia no teste |
|-----------------|------------------:|
| Somente Gabor (textura) | 91,00% |
| Somente momentos de cor | 100,00% |
| Gabor + cor | 100,00% |

As matrizes de confusão e os relatórios completos por classe (`classification_report`) estão nas saídas de cada notebook.

## Bibliotecas

Python, OpenCV, NumPy, Matplotlib, Scikit-learn, TensorFlow/Keras e kagglehub.

## Como executar

1. Abrir o notebook no **Google Colab** (Arquivo → Fazer upload de notebook, ou abrir direto do GitHub).
2. Para o notebook da CNN, ativar a GPU: **Ambiente de execução → Alterar o tipo de ambiente de execução → GPU (T4)**.
3. Executar todas as células (**Ambiente de execução → Executar tudo**). O dataset é baixado automaticamente do Kaggle.

> Se o `kagglehub` pedir autenticação, basta fazer login com a conta do Kaggle (ou baixar o dataset pelo link acima e ajustar a variável `caminho_dataset`).
