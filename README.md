# Classificação de Lesões Dermatológicas com Deep Learning

> Comparação multi-família (EfficientNet, ResNet, MobileNet, YOLOv8-cls) no HAM10000, com explicabilidade via Grad-CAM / Grad-CAM++.

---

## Índice

1. [Introdução](#introdução)
2. [Dados](#dados)
3. [Metodologia](#metodologia)
4. [Resultados](#resultados)
5. [Conclusão](#conclusão)
6. [Reprodutibilidade](#reprodutibilidade)

---

## Introdução

### Problema

Classificar imagens dermatoscópicas em 7 categorias de lesões de pele — melanoma, nevo, carcinoma basocelular, ceratose actínica, ceratose benigna, dermatofibroma e lesão vascular — para apoio ao diagnóstico precoce, especialmente relevante em regiões brasileiras com escassez de dermatologistas.

**Pergunta de pesquisa:** É possível atingir AUC-ROC ≥ 0,85 para melanoma com transfer learning sobre o HAM10000, superando um baseline convolucional clássico (ResNet18)?

**Hipótese:** Transfer learning com redes modernas (EfficientNet, MobileNet, YOLOv8-cls) + balanceamento de classes atingirá AUC-ROC ≥ 0,85 para melanoma e F1-macro ≥ 0,55, superando o ResNet18 baseline.

### Contexto e motivação

O câncer de pele é o tipo mais comum de câncer no Brasil. Melanomas detectados em estágio inicial têm sobrevida em 5 anos superior a 98%; em estágio avançado, menos de 30%. Modelos de deep learning já demonstraram desempenho comparável a dermatologistas especializados (Esteva et al., *Nature* 2017). Este projeto constrói um classificador auditável: cada predição vem acompanhada de um mapa Grad-CAM/Grad-CAM++ que evidencia quais regiões anatômicas da imagem motivaram a decisão.

### Objetivos

1. Construir pipeline reprodutível de download, organização e pré-processamento do HAM10000.
2. Conduzir EDA rigorosa identificando desbalanceamento e vieses.
3. Treinar e comparar quatro famílias de arquiteturas — **EfficientNet** (B0–B7), **ResNet** (18–152), **MobileNet** (v2/v3) e **YOLOv8-cls** (n/s/m/l/x) — com ResNet18 como baseline.
4. Implementar Grad-CAM e Grad-CAM++ para explicabilidade das predições, incluindo painéis comparativos entre modelos.
5. Documentar o projeto de forma reprodutível end-to-end via Makefile.

---

## Dados

### Fonte e licença

| Campo | Valor |
|-------|-------|
| Dataset | HAM10000 (Human Against Machine with 10000 training images) |
| Fonte | Kaggle: `kmader/skin-cancer-mnist-ham10000` |
| Licença | **CC BY-NC 4.0** — uso acadêmico permitido, uso comercial proibido |
| Acesso | Requer conta Kaggle + credenciais (ver `.env.example`) |

### Volume e formato

| Campo | Valor |
|-------|-------|
| Imagens totais | 10.015 |
| Lesões únicas | ~7.470 |
| Formato | JPEG, RGB, 600×450 px originais |
| Tamanho em disco (`data/`) | ~8 GB (imagens brutas duplicadas em `ham10000_images_part_{1,2}` + `HAM10000_images_part_{1,2}`, mais `data/organized/`) |
| Classes | 7 (mel, nv, bcc, akiec, bkl, df, vasc) |

### Variáveis principais

| Variável | Tipo | Descrição |
|----------|------|-----------|
| `image_id` | string | ID único da imagem ISIC |
| `lesion_id` | string | ID da lesão (base do split patient-level) |
| `dx` | categórica | Diagnóstico: mel / nv / bcc / akiec / bkl / df / vasc |
| `dx_type` | categórica | Método: histo, follow_up, consensus, confocal |
| `age` | numérica | Idade do paciente |
| `sex` | categórica | Sexo: male / female |
| `localization` | categórica | Localização da lesão no corpo |

### Desbalanceamento e riscos

O dataset é severamente desbalanceado: a classe `nv` (nevo) representa ~67% das imagens; `df` e `vasc` somam menos de 2%. Estratégias de mitigação:

- **Split:** ao nível de `lesion_id` (sem leakage entre splits)
- **Treino:** `WeightedRandomSampler` para balancear batches
- **Loss:** `CrossEntropyLoss` com pesos de classe inversamente proporcionais à frequência

**Viés de representatividade:** HAM10000 é composto majoritariamente por pacientes de pele clara (europeu). O modelo não deve ser usado em populações com fototipos muito distintos sem validação adicional.

### Pré-processamento

**Treino** (`src/dataset.py`, via Albumentations):
- Resize ao tamanho do modelo (224 px para a maioria; até 600 px para EfficientNet-B7)
- Flip horizontal e vertical (p=0,5)
- Rotação aleatória 90° (p=0,5)
- ShiftScaleRotate (shift=0.1, scale=0.15, rotate=45°, p=0,5)
- Distorção elástica/grid/ótica (p=0,3)
- Ruído gaussiano / blur (p=0,3)
- ColorJitter (brightness, contrast, saturation, hue)
- Normalização ImageNet (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])

**Validação / Teste:**
- Resize ao tamanho do modelo
- Normalização ImageNet

> Modelos YOLOv8-cls usam o pipeline de augmentation interno da Ultralytics em vez do Albumentations acima (ver [Stack técnica](#stack-técnica)).

---

## Metodologia

### Abordagem

Classificação supervisionada multiclasse com transfer learning. Pesos pré-treinados no ImageNet (famílias timm) ou no dataset de classificação da Ultralytics (YOLOv8-cls) são fine-tuned sobre o HAM10000. O protocolo de validação é estratificado ao nível de `lesion_id` para evitar data leakage.

### Stack técnica

| Componente | Ferramenta |
|------------|-----------|
| Linguagem | Python 3.10+ |
| Deep learning (CNNs) | PyTorch ≥ 2.1, timm ≥ 0.9 |
| Deep learning (YOLO) | Ultralytics ≥ 8.0 (YOLOv8-cls) |
| Augmentation | Albumentations ≥ 1.3 (timm) / interno (YOLO) |
| Métricas | scikit-learn |
| Visualização | matplotlib, seaborn, OpenCV |
| Tracking (opcional) | mlflow ≥ 2.10 |
| Reprodutibilidade | semente global = 42, `requirements.txt` |

### Baselines

| Modelo | Descrição |
|--------|-----------|
| Majoritário | Sempre prediz `nv`; AUC-ROC = 0,50 |
| **ResNet18** | ResNet-18 ImageNet pré-treinado, fine-tuned com mesmo pipeline |

### Pipeline

```
download_data.py         # Kaggle → data/
    ↓
src/prepare_dataset.py   # data/ → data/organized/{train,val,test}/{classe}/
    ↓
src/eda.py                # EDA → docs/figs/
    ↓
src/train.py               # treina EfficientNet/ResNet/MobileNet (timm) → checkpoints/{modelo}_best.pth
src/train_yolo.py          # treina YOLOv8-cls (Ultralytics) → runs/classify/checkpoints/yolo_{modelo}/weights/
    ↓
src/evaluate.py            # avaliação de 1 modelo → outputs/evaluation/
src/compare_models.py      # comparação de todos os modelos treinados → outputs/comparison/
    ↓
src/gradcam.py              # Grad-CAM / Grad-CAM++ (individual ou painel comparativo) → outputs/gradcam/
```

### Famílias e modelos suportados

O projeto vai além do par baseline/principal original da especificação e treina/compara **quatro famílias completas** via `src/train.py` (timm) e `src/train_yolo.py` (Ultralytics). Estado atual (✅ = checkpoint treinado presente no repositório local):

| Modelo | Params | Img padrão | Família | Status |
|--------|-------:|:----------:|---------|:------:|
| efficientnet_b0 | 5,3 M | 224 | EfficientNet | ✅ treinado |
| efficientnet_b1..b7 | 7,8–66,3 M | 240–600 | EfficientNet | não treinado |
| **resnet18** | 11,7 M | 224 | ResNet | ✅ treinado — baseline (spec) |
| resnet34..152 | 21,8–60,2 M | 224 | ResNet | não treinado |
| mobilenetv2_100 | 3,4 M | 224 | MobileNet | não treinado |
| **mobilenetv3_small_100** | 2,5 M | 224 | MobileNet | ✅ treinado |
| mobilenetv3_large_100/125 | 5,5–7,5 M | 224 | MobileNet | não treinado |
| **yolov8n-cls** | 2,7 M | 224 | YOLOv8 | ✅ treinado (25 épocas) |
| yolov8s/m/l/x-cls | 6,4–57,4 M | 224 | YOLOv8 | não treinado |

**Hiperparâmetros comuns (timm, `src/train.py`):**
- Epochs: até 50 (early stopping, patience=10)
- Batch size: 32–128 conforme modelo/GPU
- Optimizer: AdamW (lr=1e-4, weight_decay=1e-4)
- Scheduler: CosineAnnealingLR (T_max=50, eta_min=1e-6)
- Mixed precision: AMP (autocast + GradScaler)

**YOLOv8-cls (`src/train_yolo.py`):** loop de treino, augmentation e scheduler gerenciados pela API Ultralytics; hiperparâmetros configurados via CLI (epochs, batch, imgsz, device). A rodada `yolov8n` registrada em `runs/classify/checkpoints/yolo_yolov8n/` usou 30 épocas configuradas (parou em 25 por early stopping, patience=10), batch=128, imgsz=224.

> **Ordenação de classes:** o Ultralytics ordena as classes alfabeticamente pela pasta (`akiec,bcc,bkl,df,mel,nv,vasc`), diferente da ordem canônica do projeto (`mel,nv,bcc,akiec,bkl,df,vasc` — ver `src/dataset.py:CLASSES`). `src/compare_models.py` remapeia isso automaticamente ao comparar YOLO com os modelos timm.

### Protocolo de validação

| Parâmetro | Valor |
|-----------|-------|
| Split | 70% treino / 15% validação / 15% teste |
| Estratificação | Por classe, ao nível de `lesion_id` |
| Semente global | 42 |
| Vazamento | Impossível — lesão em apenas 1 split |

### Métricas e critérios de sucesso

| Métrica | Meta mínima |
|---------|-------------|
| AUC-ROC melanoma | **≥ 0,85** |
| AUC-ROC macro | ≥ 0,80 |
| F1-macro | ≥ 0,55 |
| Acurácia balanceada | ≥ 0,65 |

---

## Resultados

Comparação gerada por `src/compare_models.py` sobre o conjunto de teste, com os 4 checkpoints atualmente treinados (`outputs/comparison/model_comparison.png` e `params_vs_auc.png`):

| Modelo | Params | Accuracy | F1-macro | F1-weighted | AUC-ROC macro |
|--------|-------:|:--------:|:--------:|:-----------:|:--------------:|
| Majoritário (baseline trivial) | — | ~0,67 | — | — | 0,500 |
| **ResNet18** (baseline spec) | 11,7 M | 0,295 | 0,360 | 0,284 | 0,872 |
| MobileNetV3-Small-100 | 2,5 M | 0,613 | 0,552 | 0,650 | 0,926 |
| EfficientNet-B0 | 5,3 M | 0,655 | 0,590 | 0,688 | 0,935 |
| **YOLOv8n-cls** | 2,7 M | 0,813 | 0,681 | 0,803 | **0,954** |

**Leitura:**
- Todos os modelos superam a meta de AUC-ROC macro ≥ 0,80; os quatro também já ultrapassam a barra de 0,85 usada como referência para melanoma, mas essa é AUC **macro** (média das 7 classes) — a AUC-ROC específica da classe `mel` ainda depende de rodar `src/evaluate.py` por modelo (ver abaixo), pois `outputs/evaluation/` está vazio no momento.
- YOLOv8n-cls, apesar de ser o segundo modelo mais leve (2,7 M params), obteve o melhor resultado em todas as métricas — superando claramente o baseline ResNet18, inclusive em acurácia bruta e F1.
- ResNet18 (baseline) teve desempenho fraco em accuracy/F1 apesar de AUC macro razoável (0,872), sugerindo probabilidades mal calibradas / viés forte para a classe majoritária `nv` — compatível com o desbalanceamento do dataset e a ausência de fine-tuning tão longo quanto os demais.
- `docs/figs/` (EDA) está vazio além do `.gitkeep`: as figuras de distribuição de classes, metadados e amostras ainda não foram (re)geradas nesta cópia de trabalho — rodar `make eda` para produzi-las.

### Gráficos relevantes já gerados

| Caminho | Conteúdo |
|---------|----------|
| `outputs/comparison/model_comparison.png` | Accuracy / F1-macro / F1-weighted / AUC-macro dos 4 modelos treinados |
| `outputs/comparison/params_vs_auc.png` | Trade-off parâmetros × AUC-ROC macro |
| `outputs/gradcam/*_comparison_gradcam++.png` | 14 painéis Grad-CAM++ comparando os modelos lado a lado em imagens de teste |
| `runs/classify/checkpoints/yolo_yolov8n/confusion_matrix{,_normalized}.png` | Matriz de confusão do YOLOv8n-cls (saída nativa Ultralytics) |
| `runs/classify/checkpoints/yolo_yolov8n/results.png`, `results.csv` | Curvas de treino/val e histórico por época do YOLOv8n-cls |

Ainda pendentes nesta cópia de trabalho (gerados sob demanda pelos comandos indicados):
- `docs/figs/` (EDA) — `make eda`
- `outputs/evaluation/{modelo}_confusion_matrix.png`, `{modelo}_roc_curves.png` (por modelo timm, com AUC por classe incl. melanoma) — `make evaluate-baseline` / `src/evaluate.py`

### Análise de erros

[TODO] — aprofundar com `src/evaluate.py` por modelo (matriz de confusão e ROC por classe, incl. `mel`).

### Comparação com a hipótese

A hipótese original (EfficientNet-B3 superando ResNet18) foi parcialmente reformulada: o projeto passou a comparar 4 famílias em vez de um único par baseline/principal. Entre os checkpoints já treinados, o modelo com melhor resultado é o **YOLOv8n-cls**, não a família EfficientNet como inicialmente hipotetizado — resultado a validar quando as demais variantes (EfficientNet-B3, ResNet50+, MobileNetV3-Large etc.) forem treinadas.

---

## Conclusão

### Principais achados

- Com apenas 4 dos ~21 modelos suportados treinados, já é possível superar a meta de AUC-ROC macro (≥0,80) e a de F1-macro (≥0,55) — YOLOv8n-cls e EfficientNet-B0 atingem F1-macro de 0,681 e 0,590, respectivamente.
- O baseline ResNet18 da especificação, apesar de AUC-ROC macro competitiva, tem a pior acurácia/F1 do grupo — reforça a necessidade de olhar métricas por classe (não só AUC agregada) antes de declarar um modelo "bom" em um dataset tão desbalanceado.

### Limitações

- Dataset majoritariamente de pele clara (fototipos I–III); desempenho em fototipos V–VI requer validação.
- Modelo de apoio ao diagnóstico — não substitui avaliação médica qualificada.
- AUC-ROC específica de melanoma (métrica-alvo da pergunta de pesquisa) ainda não reportada por modelo — pendente de `src/evaluate.py`.
- `checkpoints/yolo_yolov8n` é hoje um symlink quebrado (aponta para um caminho absoluto de outra cópia do projeto); os pesos reais e válidos do YOLOv8n treinado estão em `runs/classify/checkpoints/yolo_yolov8n/weights/best.pt`. Corrigir o link (ou o caminho esperado por `src/compare_models.py` / `src/train_yolo.py`) antes de rodar `make compare` novamente.
- EfficientNet-B3 (modelo "principal" original da spec) ainda não foi treinado nesta cópia de trabalho.

### Trabalhos futuros

- Treinar EfficientNet-B3 (modelo principal da spec) e as demais variantes das 4 famílias para uma comparação completa.
- Rodar `src/evaluate.py` por modelo para obter AUC-ROC e matriz de confusão por classe, com foco em `mel`.
- Regenerar as figuras de EDA (`make eda`) para esta cópia de trabalho.
- Corrigir o symlink/caminho de checkpoint do YOLOv8n-cls.

---

## Reprodutibilidade

### Requisitos

- Python 3.10+
- CUDA 11.8+ (opcional; CPU funciona)
- Conta Kaggle com acesso ao dataset `kmader/skin-cancer-mnist-ham10000`
- Sistema operacional testado: Ubuntu 22.04
- Semente global: **42**

### Instalação

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

`requirements.txt` inclui: `torch`, `torchvision`, `timm`, `albumentations`, `ultralytics` (YOLOv8-cls), `mlflow` (tracking opcional), `kaggle`/`kagglehub`, `scikit-learn`, `matplotlib`, `seaborn`, `opencv-python`, `python-dotenv`.

### Obter os dados

```bash
cp .env.example .env
# Edite .env com suas credenciais Kaggle:
# KAGGLE_USERNAME=seu_usuario_kaggle
# KAGGLE_KEY=sua_chave_kaggle

make download    # baixa o dataset (~3 GB)
make prepare     # organiza em train/val/test por classe
make eda         # gera figuras de EDA em docs/figs/
```

### Executar o pipeline

**Modelos da especificação (baseline + principal):**

```bash
make train-baseline     # treina ResNet18 (baseline)
make train-main         # treina EfficientNet-B3 (modelo principal)
make evaluate-baseline  # avalia ResNet18 no conjunto de teste
make evaluate-main      # avalia EfficientNet-B3 no conjunto de teste
make compare            # tabela e gráfico comparativo (todos com checkpoint disponível)
make gradcam            # mapas Grad-CAM++ (EfficientNet-B3)
```

**Famílias completas (opcional, para explorar mais variantes):**

```bash
make train-efficientnet-all   # B0 → B7
make train-resnet-all         # 18 → 152
make train-mobilenet-all      # v2_100, v3_small/large
make train-yolo-all           # yolov8 n/s/m/l/x-cls (via src/train_yolo.py)
```

**Pipelines agregados:**

```bash
make pipeline-spec   # download → prepare → eda → baseline + principal → evaluate → compare → gradcam
make all              # pipeline completo, incluindo todas as famílias + YOLO
make clean             # remove checkpoints/, outputs/, docs/figs/
```

### Grad-CAM individual ou comparativo

```bash
# Um modelo, uma imagem
python src/gradcam.py --model-name efficientnet_b0 \
    --checkpoint checkpoints/efficientnet_b0_best.pth \
    --image data/organized/test/mel/ISIC_0024306.jpg

# Painel comparativo entre modelos treinados (usado para gerar outputs/gradcam/*_comparison_gradcam++.png)
python src/gradcam.py --compare --include-yolo --data-dir data/organized
```

### Artefatos gerados

| Caminho | Conteúdo | Tamanho observado |
|---------|----------|-----------------|
| `checkpoints/{modelo}_best.pth` | Pesos do melhor modelo timm por época | 6–45 MB por modelo |
| `runs/classify/checkpoints/yolo_{modelo}/weights/{best,last}.pt` | Pesos YOLOv8-cls + curvas/matriz de confusão nativas | ~6 MB (yolov8n) |
| `outputs/evaluation/` | Matriz de confusão + curvas ROC por modelo (`src/evaluate.py`) | vazio no momento; ~2 MB quando gerado |
| `outputs/gradcam/` | Painéis comparativos Grad-CAM++ | 23 MB (14 imagens) |
| `outputs/comparison/` | `model_comparison.png`, `params_vs_auc.png` | ~1 MB |
| `docs/figs/` | Figuras da EDA (`make eda`) | vazio no momento (só `.gitkeep`) |
| `data/` | Imagens brutas + `data/organized/{train,val,test}` | ~8 GB |
