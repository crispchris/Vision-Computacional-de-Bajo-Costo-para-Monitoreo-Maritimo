# Visión computacional de bajo costo para monitoreo marítimo

Código del Proyecto de Título que explora el uso de Tiny Machine Learning para la detección de embarcaciones mediante imágenes aéreas.

* **Autor:** Matías Ignacio Díaz Castro
* **Profesor guía:** Christoffer Löffler
* Escuela de Ingeniería Informática, Pontificia Universidad Católica de Valparaíso, 2026

## Qué no incluye este repositorio

* **Dataset, pesos y modelos comprimidos.** Los scripts de subida y descarga usan los repos definidos en `Auxiliar/hf_hub.py`.
* **Resultados**: `Excel/` y las métricas medidas. Los scripts generan los Excel al ejecutarse.
* **Headers de modelo de Arduino**: `model_config.h` y `model_data.h` los genera `Auxiliar/Compressed/deploy_to_arduino.py`.
  `person_model.h` (de `person_check`) es `person_detect.tflite` de
  [tflite-micro](https://github.com/tensorflow/tflite-micro) convertido a un arreglo de C; sin él, `person_check` no compila.
* **Logs de entrenamiento y salidas de los notebooks.**

Los scripts `job_*.sh` son para SLURM: antes de usarlos, reemplaza `/path/to` por la ruta real. Los de subida
(`job_upload_*.sh`) se lanzan con `submit_upload.ps1`, un script local que no está en el repositorio.

## Licencia

El código se distribuye bajo [AGPL-3.0](LICENSE). Componentes de terceros, cada uno con su propia licencia:

| Componente | Uso | Licencia |
|---|---|---|
| [Ultralytics](https://github.com/ultralytics/ultralytics) | dependencia (YOLO26) | AGPL-3.0 |
| [esp-detection](https://github.com/espressif/esp-detection) | se descarga al usar `espdet.py` | AGPL-3.0 |
| [arduino-esp32](https://github.com/espressif/arduino-esp32) | `camera_pins.h`, copiado de su ejemplo CameraWebServer | LGPL-2.1 |

## Fuentes del dataset

Según el anexo B del informe final. `dsY` son videos aéreos de YouTube y `dsP`, datasets públicos de
Roboflow Universe. La licencia AGPL-3.0 de este repositorio no cubre estos materiales: la licencia
estándar de YouTube no permite redistribuir los fotogramas, por eso aquí solo se enlazan los videos.

| ID | Fuente | Licencia |
|---|---|---|
| dsY0 | [Barco navegando 4K - Vídeo GRATIS Libre de Copy Right #4K](https://www.youtube.com/watch?v=MsBM4ZLe8GY) | No disponible |
| dsY1 | [Carguero CSAV Cisnes, Costa Valparaíso, Chile, Dron 4k](https://www.youtube.com/watch?v=xUTgnuBmvws) | YouTube estándar |
| dsY2 | [Viña del Mar en 4K: Increíble vista aérea con drone](https://www.youtube.com/watch?v=RQZKr-weFd4) | YouTube estándar |
| dsY3 | [Valparaiso, CHILE 4k ULTRA HD \| Drone footage](https://www.youtube.com/watch?v=eg66OUqGr4c) | YouTube estándar |
| dsY4 | [Queen Mary 2 Arriba a Valparaíso de Noche](https://www.youtube.com/watch?v=j2831I9gMPk) | YouTube estándar |
| dsY5 | [Buque frutero saliendo de Valparaíso, Puerto 4k (UHD)](https://www.youtube.com/watch?v=ZG_-f1NdIqo) | YouTube estándar |
| dsY6 | [Pilot boat and ships, Storm Isha](https://www.youtube.com/watch?v=C7eLJCNf_wc) | YouTube estándar |
| dsY7 | [DRONEVIEW - Porto Beach Portugal By Stormy Weather 4K](https://www.youtube.com/watch?v=5e24cu8qp5k) | YouTube estándar |
| dsY8 | [PURI \|\|SEA BEACH\|\| \|\|CINEMATIC DRONE SHOT\|\| 4K VIDEO\|\|](https://www.youtube.com/watch?v=fH-Ukslrikc) | YouTube estándar |
| dsY9 | [San Juan Night at La Cala de Finestrat, Drone 4K \| Costa Blanca](https://www.youtube.com/watch?v=onEwfKMua84) | YouTube estándar |
| dsY10 | [4K Drone Aerial Cinematography LoFi (City, Ocean, Nature, Night)](https://www.youtube.com/watch?v=qDtf4vwZ4sg) | YouTube estándar |
| dsY11 | [Pilot Boat Night Operation - Drone 4K](https://www.youtube.com/watch?v=BEn4FnFuQrA) | YouTube estándar |
| dsY12 | [World's first commercial drone delivery at night](https://www.youtube.com/watch?v=gS9525BW65E) | YouTube estándar |
| dsY13 | ['Maskulin' & 'Thunder Child II' in storm](https://www.youtube.com/watch?v=PaHK2lXV23Y) | YouTube estándar |
| dsY14 | [(Night) Drone visit to Cargo Vessel Yasa Unsal Sunar from Marshal Islands while moored in Kitimat](https://www.youtube.com/watch?v=TwZNY4BdlL0) | YouTube estándar |
| dsY15 | [P&O Arvia \| Maiden Voyage \| Southampton \| 23/12/22 \| Drone Cinematic Night \| 4K 5K UHD](https://www.youtube.com/watch?v=vRS_Pwd6flI) | YouTube estándar |
| dsY16 | [Bayonne Bridge Sunset and Night Ship Watching 4K Drone](https://www.youtube.com/watch?v=d4HEv5-gms8) | YouTube estándar |
| dsY17 | [Most Incredible drone shots from The Ocean Race](https://www.youtube.com/watch?v=h04_4Msuw2k) | YouTube estándar |
| dsP0 | [ship Dataset](https://universe.roboflow.com/test-3aiq5/ship-y3roi), usuario «test», Roboflow Universe, 2024 | CC BY 4.0 |
| dsP1 | [Aerial views of boats Dataset](https://universe.roboflow.com/david-scanu-mfhtq/aerial-views-of-boats), David Scanu, Roboflow Universe, 2024 | CC BY 4.0 |

## Estructura del proyecto

```
Vision-Computacional-de-Bajo-Costo-para-Monitoreo-Maritimo
├─ Dataset                     <- fuera de git
│  ├─ labeled
│  │  ├─ correct-labels
│  │  │  ├─ train              <- entrada del pipeline: images/ + labels/ (dsY, dsP)
│  │  │  └─ test               <- set de test: fuentes que ningún run ve (dsT)
│  │  └─ uncorrect-labels      <- material crudo por revisar
│  │     ├─ train              <- video N (dsY), public N (dsP)
│  │     └─ test               <- source N (dsT)
│  └─ unlabeled
│
├─ Trainings                   <- entrenamiento
│  ├─ fold_pipeline.py
│  ├─ train_YOLO.py
│  ├─ train_final.py
│  ├─ model_store.py           <- dónde vive cada ejecución (Trained_models/<grupo>/<ejecución>)
│  ├─ project_paths.py         <- todas las rutas del proyecto (Dataset, Videos, Trained_models...)
│  ├─ dataset_names.py         <- qué dice el nombre de un archivo: fuente (dsY/dsP/dsT) y grupo
│  └─ multi_train.py
│
├─ Auxiliar
│  ├─ Datasets                 <- preparación y mantenimiento del dataset
│  ├─ Models                   <- modelos entrenados: simulación, inspección y evaluación
│  ├─ Compressed               <- modelos comprimidos: compresión, despliegue y medición en la placa
│  └─ hf_hub.py                <- usuario y repos de Hugging Face (dataset, modelos, comprimidos)
│
├─ Pre_trained_models          <- pesos base (yolo26n.pt), fuera de git
├─ Trained_models              <- salidas de entrenamiento: <grupo>/<ejecución>/ + <grupo>/group_config.json (fuera de git)
├─ Arduino/ship_detector       <- sketch de la placa (lo prepara deploy_to_arduino.py)
├─ Compressed_models           <- salidas de compress_model.py, <base>/<modelo>/ (fuera de git)
├─ Excel                       <- todos los Excel del proyecto (fuera de git)
│  ├─ Original                 <- modelos entrenados: model_metrics.xlsx (métricas por fold, compare_models.py)
│  └─ Compressed               <- modelos comprimidos (deployment_metrics.py): sim_metrics.xlsx (simulación en el PC),
│                                 bench_metrics.xlsx (benchmark en la placa), on_device_metrics.xlsx (mAP en la placa)
├─ Videos / Results_realtime / logs / runs
├─ job_training.sh  job_compress.sh  job_download_dataset.sh  job_download_models.sh  job_upload_models.sh  job_upload_compressed.sh  job_del_cache.sh <- SLURM
└─ requirements.txt            <- el único entorno (.venv): entrenamiento, compresión y despliegue
```

---

## Entrenamiento (`Trainings/`)

* **`fold_pipeline.py`** — **El corazón del proyecto.** Única implementación del
  preprocesado y de los reportes de composición. Convierte `correct-labels` en folds
  de validación cruzada: empareja imágenes con labels y valida las anotaciones,
  recorta las fuentes sobrerrepresentadas, adelgaza el fondo, construye los estratos
  y reparte los grupos entre folds. Todo lo demás lo importa; **no se ejecuta solo**.
  Antes esta lógica estaba copiada en tres archivos que se desincronizaron.

* **`train_YOLO.py`** — Entrena los modelos YOLO. Corre validación cruzada k-fold
  (una corrida por fold) o un único modelo sobre todo el dataset con `--full-train`.
  Solo entrena: para ver qué folds produciría una configuración, usa `simulate_folds.py`.

* **`train_final.py`** — Reentrena la configuración ganadora de la validación cruzada
  sobre el 100% de sus datos: la CV elige la configuración, no el modelo, y cada fold
  vio solo el 80%. Entrena con la semilla de un run del grupo (`--data-from`), cuyo
  conjunto curado reproduce y verifica contra sus listas de folds, de modo que el
  holdout de `compare_models.py` sigue sin verse. Sin validación no hay early stopping:
  se detiene en la mediana de la mejor época de todos los folds del grupo, manteniendo
  el calendario de `--epochs` (LR y `close_mosaic` siguen la trayectoria que vivieron
  los folds). Los argumentos de entrenamiento se comprueban contra los `args.yaml` del
  grupo. Deja el modelo en `<grupo>_final/full_train`.

* **`multi_train.py`** — Lanza un script de entrenamiento N veces con semillas
  distintas, generando `{base_name}_1..N`. Es lo que invoca `job_training.sh`.

---

## Análisis de modelos y folds (`Auxiliar/Models/`)

* **`simulate_folds.py`** — Reporta qué le hace el preprocesado a los datos, sin
  entrenar: qué fuentes entran, cuánto se recorta cada una, cómo quedan los estratos
  y cómo se reparte cada fold. Usa el mismo `fold_pipeline.py` que el entrenador, así
  que lo que muestra es exactamente lo que recibiría un entrenamiento.
  Con `--trials N` repite la simulación N veces y reporta la **estabilidad** de la
  distribución (media ± desviación por fuente), que es la forma de saber si una fuente
  queda mal repartida por azar o por estructura del dataset.

* **`inspect_fold.py`** — Exporta el conjunto de validación de un fold a una carpeta
  compatible con el BBox Viewer, para revisar visualmente qué ve el modelo. Usa
  `--copy` en Windows.

* **`inspect_unseen.py`** — Inspección visual de un modelo (`--model A_PTF_2 --fold 1`,
  o un `*_final`) sobre las imágenes del pool que su run no usó para entrenar ni validar,
  las que el preprocesado descartó. Cada salida muestra la imagen dos veces lado a lado,
  la clasificación real a la izquierda (verde) y la inferencia del modelo a la derecha
  (rojo, con su confianza), bajo una franja que marca si es de una **escena no vista** o de una **escena
  conocida** (otros frames de esa escena `dsY<n>-<m>`, o copias de esa foto dsP, estaban
  en train/val): ahí un buen resultado puede ser memoria y no aprendizaje. Toma una
  muestra por fuente (`--per-source`) y deja un `index.csv` con TP/FP/FN por imagen para
  ubicar los fallos. Salida en `Auxiliar/predicts/unseen/`. No es un set de test: para
  métricas está `compare_models.py`.

* **`eval_analysis.ipynb`** — **Toda la evaluación de modelos, en un solo sitio.**
  Corre la inferencia, empareja detecciones con la verdad de campo y produce las
  figuras PDF del capítulo de resultados (`figures/`) más sus fragmentos LaTeX.

  Secciones: §2 inferencia (la única celda lenta) · §4-§8 punto de operación,
  matrices de confusión, taxonomía de errores, calidad de cajas y rendimiento por
  tamaño · §9 dificultad por fuente, **§9.1** condiciones (brillo y tamaño) frente
  a rendimiento con correlación de Spearman, **§9.2** lámina de fallos
  representativos · §10 estabilidad entre ejecuciones · §12 exporta
  `eval_cache/<id>_eval.json` si quieres conservar los resultados entre sesiones.

* **`groups_comparison.ipynb`** — Compara **cualquier número de grupos** a partir de
  las métricas por fold que `compare_models.py` ya guardó en `Excel/Original/model_metrics.xlsx`, sin
  inferir nada (corre en segundos). Revisa el Excel contra `Trained_models/` (folds sin
  evaluar y filas cuyo SHA ya no coincide con el `best.pt`) e imprime el comando de
  `compare_models.py` que lo pone al día. Figuras en `Figures/groups_comparison/<en|es>/`:
  resumen por métrica, mapa de métricas, matriz de pruebas de Welch con Holm, precisión
  frente a *recall* y estabilidad. `eval_analysis.ipynb` queda para el análisis detallado
  entre dos categorías.

* **`cv_stats.py`** — La regla única de agregación de métricas, compartida por
  `compare_models.py`, `metrics_excel.py` y los dos notebooks: la métrica se calcula en
  cada fold, el valor de un run es la media de sus folds, y el grupo se reporta como media
  ± desviación estándar muestral (`ddof=1`) de sus runs. Con un solo run la desviación es
  "n/a", nunca 0.

* **`evaluate_realtime.py`** — Evalúa rendimiento en video / tiempo real.
* **`compare_models.py`** — Compara las métricas por fold de los modelos YOLO de uno o
  más grupos (`--group`, `--ids`, `--compare A B [C ...]`). Con `--compare` contrasta
  cada par de grupos con un test de Welch sobre los promedios de cada run (con
  corrección de Holm si son más de dos) y elige el mejor fold sobre un único holdout
  común a todos los grupos comparados: imágenes del pool que ningún fold comparado
  usó. Para rankear varios grupos, compáralos en una sola llamada. Con `--group` hace lo
  mismo dentro de un solo grupo: mide sus folds sobre el holdout de ese grupo, ordena
  las ejecuciones por la media de sus folds (la mejor es la que se pasa a
  `train_final.py --data-from`) y guarda esa elección en el `group_config.json` del
  grupo, bajo `selection`. Con `--finals A_final B_final ...` compara modelos finales
  entre sí sobre las imágenes que ninguno usó para entrenar, con las métricas de dsY y
  dsP también por separado. Guarda las métricas
  en `Excel/Original/model_metrics.xlsx` (`metrics_excel.py`) junto al SHA de cada `best.pt` y las
  reutiliza mientras los pesos no cambien (`--force` vuelve a validar). Con
  `--final <grupo>_final` mide además los modelos de `train_final.py` sobre el mismo
  holdout y los compara con la media ± desviación de los folds de su grupo. Con
  `--test` mide además, después del veredicto, cada fold y modelo final sobre el set
  de test (`correct-labels/test`): se reporta aparte y nunca decide nada, porque
  elegir un modelo por su nota en test lo convertiría en otro set de validación.
  `--test-only` mide solo el set de test, sin los val propios, el holdout ni el
  veredicto, para correrlo al mismo tiempo que la misma llamada sin `--test`. Con
  `--mlflow` copia además todo lo medido, los tests, el veredicto y el reporte a MLflow
  (`mlflow_tracking.py`), en `Auxiliar/Models/mlflow/`; se explora con
  `mlflow ui --backend-store-uri sqlite:///Auxiliar/Models/mlflow/mlflow.db`. El Excel
  sigue siendo la caché: MLflow es solo un espejo para navegar y graficar.
* **`download_model.py`**, **`upload_model.py`**, **`file_cleaner.py`** — Utilidades de
  transferencia y limpieza de modelos. En Hugging Face cada grupo es una carpeta
  `<sección>/<grupo>/` con un `<ejecución>.zip` por ejecución y su `group_config.json` (la
  configuración de entrenamiento de cada ejecución); la sección es `PTF/` para los grupos
  `*_PTF` y `PT/` para el resto (FYT y NA_PTm incluidos), y existe solo en el repo: localmente
  quedan en `Trained_models/<grupo>/<ejecución>/`. Un grupo nuevo se sube a la sección que
  indique `upload_model.py --section PTF|PT`, o si no a la que da su nombre; un grupo que ya
  está en el repo no se mueve.
  `--group NA_PTF A_PTF` baja o sube grupos
  completos, `--folders NA_PTF_1` ejecuciones sueltas y `download_model.py --section PTF` todos
  los grupos de una sección (igual quedan en `Trained_models/<grupo>/<ejecución>/`). El usuario y los tres repos (dataset,
  modelos entrenados, modelos comprimidos) están solo en [`Auxiliar/hf_hub.py`](Auxiliar/hf_hub.py),
  junto con lo que comparten todos los scripts de subida y bajada (credenciales, crear el
  repo, comprimir y extraer los zip).
* **`check_model.py`** — `--inventory` lista cada grupo con su configuración (aumentaciones,
  preprocesado, imgsz, modelo de partida), sus ejecuciones y folds, y el total de
  modelos entrenados; `--downloaded` / `--not-uploaded` comparan local contra Hugging Face.
* **`reorganize_models.py`** — Pasa `Trained_models/` (`--local`) o el repo
  (`--remote`) del formato plano `<ejecución>` al de grupos, y con `--sections` mueve los
  grupos del repo a `PTF/` y `PT/` (`--delete-retired` borra los `Q_*`).

---

## Compresión y despliegue en el XIAO ESP32-S3 Sense (`Auxiliar/Compressed/`)

La placa corre los modelos con **ESP-DL**, el motor de inferencia de Espressif, que el
núcleo Arduino esp32 3.3.12 ya trae precompilado (ESP-DL 3.3.11). Los modelos se
cuantizan con **esp-ppq**, el cuantizador de Espressif, al formato `.espdl`. Todo corre en
el mismo `.venv` del entrenamiento (`requirements.txt`), en el clúster o en el PC (Linux o
WSL):

```bash
cd Auxiliar/Compressed
python espdet.py                                                    # 0. una vez: ESPDet-Pico (nodo de login)
python ../Models/download_model.py --folders A_192_PTF_1             # 1. bajar el run
python compress_model.py --folder-id A_192_PTF_1 --fold 0 --imgsz 192 \
    --techniques all --quantize qat --device 0                      # 2. comprimir (GPU)
python deploy_to_arduino.py --latest --upload                       # 3. headers, compilar, flashear
python board_check.py --board http://<ip-de-la-placa> --camera 5    # 4. placa vs PC
```

* **`compress_model.py`** — Tres técnicas, solas o combinadas (`--techniques`), sobre el
  modelo entrenado del fold (YOLO26n), cada una con el método de su librería. Solo la
  destilación cambia el modelo por otro, el estudiante:
  * **Destilación** (`--distill-epochs`): entrena desde cero un estudiante más pequeño con
    `model.train(distill_model=<modelo del fold>)` de Ultralytics. El estudiante por defecto
    es ESPDet-Pico de Espressif, tal como lo define
    [esp-detection](https://github.com/espressif/esp-detection) (≈0,36 M parámetros).
    [`espdet.py`](Auxiliar/Compressed/espdet.py) descarga esp-detection en un commit fijo,
    verificado por SHA-256, a `Auxiliar/Compressed/third_party/` (ignorado por git), y registra
    sus módulos en Ultralytics. En un nodo sin internet, correr antes
    `python Auxiliar/Compressed/espdet.py` desde el nodo de login.
  * **Pruning** (`--prune`): poda canales completos con torch-pruning de forma iterativa:
    `--prune-steps` ciclos de podar una parte y recuperar con un fine-tune
    (`--prune-epochs` cada uno), destilando si la destilación está activa. Los canales quedan
    en múltiplos de 16 (`--prune-round-to`), lo que necesitan los núcleos rápidos de ESP-DL en
    el S3. Los módulos de atención de YOLO26n no se podan, igual que en el fork
    [YOLO-Pruning-RKNN](https://github.com/heyongxin233/YOLO-Pruning-RKNN) de Torch-Pruning:
    si quedan como raíz de poda, torch-pruning 1.6.1 no termina de agrupar los canales
    (issue #454 de Torch-Pruning, el mismo cuelgue con YOLO11).
  * **Cuantización** (`--quantize`), con esp-ppq para ESP-DL (por tensor, escalas potencia
    de 2). `ptq` calibra; `qat` además entrena el grafo cuantizado con esp-ppq (por defecto
    SGD con *learning rate* 1e-6, el del tutorial QAT de Espressif) y mide un **control**: la misma época de ajuste fino sobre la red en punto
    flotante, porque el QAT entrena con etiquetas y parte de su ganancia es entrenamiento
    extra. Luego se fusionan las LUT y se exporta el `.espdl`.
    * **YOLO26** sigue la exportación documentada por Espressif (`esp-dl`, tutorial
      `quantize_yolo26` y `models/yolo26`): su rama **uno-a-uno sin NMS** (con la que se
      entrenó y seleccionó el maestro), precisión **mixta** con INT16 en las salidas del
      cuello y la cabeza y activaciones Swish por tabla (LUT), el resto int8
      (`--espdl-precision mixed`; `int8` es la ablación). La placa la decodifica como
      `yolo26.cpp` de Espressif (top-k por puntaje, sin NMS).
    * **ESPDet** (el estudiante) se cuantiza int8 con ecualización entre capas, como lo hace
      esp-detection, y la placa lo decodifica con el `ESPDetPostProcessor` (con NMS).
    * **Calibración de activaciones** (`--espdl-calib`): todas las exportaciones usan el
      percentil 99,99 por defecto. Hasta el 2026-11-23 el estudiante ESPDet y la ablación
      int8 usaban KL, el valor por omisión de ESP-DL. KL puede hacer
      colapsar un modelo: el relleno gris del *letterbox* deja un valor constante por canal, eso
      genera picos en el histograma y uno de ellos puede llevar a KL a elegir límites int8
      demasiado estrechos. Ninguno de los dos
      es mejor en general (Wu et al., 2020, arXiv:2004.09602, sec. 4.2, tabla 5); KL es el que
      tiene un modo de fallo que todas las entradas de este despliegue pueden activar. Se usa
      un mismo criterio para todos los modelos, no el mejor por modelo, para que el holdout no
      se vuelva un conjunto de selección. `--espdl-calib kl` reproduce los modelos antiguos y
      encuentra sus carpetas; con el valor por defecto, una receta ESPDet ya comprimida con KL
      va a una carpeta `_v2`. [`requantize_espdl.py`](Auxiliar/Compressed/requantize_espdl.py)
      vuelve a cuantizar un modelo ESPDet ya comprimido con otra calibración, sin reentrenar,
      en una carpeta nueva (`<modelo>_<algoritmo>`).

  **Exactitud con la entrada de la cámara.** Tras el `.espdl`, `compress_model.py` mide dos
  filas más (`original_camera` y `espdl_camera`, se omiten con `--no-camera-eval`): cada imagen
  de evaluación como la entrega la cámara (QVGA en JPEG) y como la ajusta ESP-DL a la entrada
  del modelo (*letterbox* con vecino más cercano), guardada en PNG con sus etiquetas llevadas
  al mismo encuadre y medida con el `val()` de Ultralytics. Como la simulación de esp-ppq es
  exacta a la placa, `espdl_camera` son las métricas del modelo en el dispositivo; la caída
  se separa en cámara (`original` → `original_camera`) y cuantización.

  **Latencia en el dispositivo** (`deploy_to_arduino.py --upload --bench N`): compila el sketch
  en modo medición (solo cámara y modelo: sin WiFi, servidor ni instantáneas), mide N cuadros
  con `esp_timer` tras 3 de calentamiento y guarda en `bench.json`, junto al modelo, media,
  desviación, mínimo, p50, p95 y máximo de `run()` (la inferencia) y de la cadena completa
  (decodificar JPEG + preproceso + `run()` + postproceso), con la espera de la cámara aparte,
  y la memoria del modelo (RAM interna y PSRAM) que informa ESP-DL.
  [`deploy_table.py`](Auxiliar/Compressed/deploy_table.py) arma la tabla LaTeX de despliegue con
  una fila por modelo comprimido: tamaño del `.espdl` (KB), mAP50 y mAP50-95 antes y después
  de cuantizar (`--set`, `--camera`), RAM interna, PSRAM y la mediana y el percentil 95 de la
  latencia (`--latency pipeline|run`); lo que no se midió queda como `--` con un aviso.
  [`deployment_metrics.py`](Auxiliar/Compressed/deployment_metrics.py) hace lo mismo para varios
  modelos de una vez, con el mAP simulado en el PC y la latencia y la memoria medidas en la
  placa, en dos libros que se unen por las columnas *Model* y *.espdl SHA*: flashea en modo
  medición cada modelo sin un `bench.json` válido (mismo `.espdl` por SHA-256 y al menos
  `--frames` cuadros, 100 por defecto) y lee el benchmark. `Excel/Compressed/sim_metrics.xlsx`
  (`--sim-excel`) guarda la simulación en el PC, que es solo un diagnóstico: *Simulation* (una
  fila por modelo con tamaño, mAP antes/después, precisión y *recall*) y *Quality* (antes/después
  en cada conjunto de evaluación y vista). `Excel/Compressed/bench_metrics.xlsx` (`--bench-excel`) guarda
  lo medido en la placa: *Bench* (una fila por modelo con RAM, PSRAM, latencia y FPS) y
  *Latency* (cada etapa del cuadro). Con `--dry-run`
  dice qué mediría y cuánto tardaría;
  `--no-bench` no corre el *benchmark* y usa los `bench.json` que haya; `--restore` deja la
  placa con el sketch normal al final.
  Con `--holdout-groups G1 G2` (y `--holdout-per-source`, como en `compress_model.py`) todos
  los modelos seleccionados se miden en **un mismo holdout común**: imágenes que no vio ningún
  fold de esos grupos ni la base de ningún modelo seleccionado (como `compare_models.py
  --finals`; su id depende de qué modelos participan, así que se seleccionan juntos los que se
  van a comparar). Si el `report.json` ya midió ese mismo holdout (mismo id) se reutiliza; si
  no, el float y el `.espdl` (simulación de esp-ppq) se evalúan en el PC y quedan guardados en
  `common_holdout.json` dentro de la carpeta del modelo. Si las filas del Excel quedan en
  conjuntos distintos, el script lo advierte.

  **Solo el modelo en la placa (`--raw-maps`).** En la tabla, el mAP es **simulado por
  completo**: el `.espdl` se evalúa en el PC con la simulación de esp-ppq (un diagnóstico; la exactitud que
  se reporta en la tesis sale de la placa con `--on-device`). Con `--raw-maps` se mide además **en la placa** sobre 100 imágenes fijas del
  holdout común (semilla 0; `--raw-maps N` cambia la cantidad): se flashea
  el sketch con `EVAL_SERIAL` (sin cámara ni WiFi), el PC envía cada tensor de entrada int8 en
  bloques de 8 KB confirmados por la placa, la placa ejecuta `Model::run()` y devuelve los seis
  mapas, y `val()` los puntúa; las mismas N imágenes se puntúan también con la simulación, y
  la diferencia máxima entre mapas queda en LSB. Es el esquema del *runner* de MLPerf Tiny
  (Banbury et al., 2021, §5.3), que mide la exactitud en el dispositivo. Resultado en
  `on_device.json` y en las columnas *Raw maps* de la hoja *Simulation*.

  **Todo medido en la placa (`--on-device`).** En vez de la tabla, `deployment_metrics.py
  --on-device` (con `--models` y `--holdout-groups`) mide el pipeline desplegado completo: por
  cada imagen del holdout común (`--images N` toma un subconjunto fijo), el PC solo simula la
  captura (QVGA en JPEG) y la placa ejecuta el resto tal como en el despliegue (decodificación,
  preprocesado de ESP-DL, `Model::run()` y posprocesado), con los umbrales de `val()`
  (confianza 0,001, 300 cajas). El mAP se calcula con el emparejamiento y `ap_per_class` de
  Ultralytics. Además registra `Model::test()`, la memoria, la latencia por etapa, el
  *benchmark* con la cámara, la simulación de los mismos JPEG (para comparar) y, con `--float`,
  el modelo en punto flotante en la misma vista. Guarda cada imagen al medirla y retoma si se
  interrumpe; si la placa deja de responder, la reinicia y repite la imagen (hasta 3 intentos).
  Relanzar un modelo ya medido no usa la placa ni pierde el resultado de `Model::test()`.
  Con `--reuse-images`, un holdout nuevo parte de las imágenes que el mismo modelo ya midió en
  otro holdout con el mismo `.espdl` y los mismos ajustes (la placa es determinista: mismo
  `.espdl` y mismo JPEG, misma respuesta). `--reuse-verify` de ellas (20 por defecto) se miden
  de nuevo y el resumen dice cuántas dieron exactamente las mismas detecciones.
  Resultados en `Excel/Compressed/on_device_metrics.xlsx` (hoja *OnDevice*).
  Cada mAP en placa va con su **intervalo del 95 %**, igual que la diferencia placa − simulación.
  La hoja *OnDevicePairs* trae la diferencia entre cada par de modelos medidos en la misma
  llamada. Los intervalos salen de un *bootstrap* que remuestrea **grupos completos dentro de
  cada fuente**: una escena de video, o una foto con sus copias aumentadas. Se remuestrean grupos
  y no imágenes porque los cuadros de una misma escena no son casos independientes. Se hace dentro
  de cada fuente porque el holdout toma un número fijo de imágenes por fuente. Son 1000
  remuestreos con semilla 0, y todos los modelos usan los mismos sorteos, así que las diferencias
  son pareadas. Una fuente con una sola escena (dsY3, dsY9) entra siempre completa, así que el
  intervalo no ve cuánto cambiaría el resultado con otra escena de esa fuente.

  **Elegir y reportar con imágenes distintas.** En un fold, su partición de validación solo
  **elige** (el `best.pt` de cada etapa que entrena, la época del QAT y la de su control) y
  todas las etapas se **reportan** en el **holdout de su grupo**: las imágenes con las que
  `compare_models.py --group` ordena las ejecuciones y que ningún fold del grupo usó para
  entrenar ni validar. Reportar en la misma partición que eligió la época daría cifras
  optimistas (Cawley y Talbot, 2010, JMLR 11, secs. 4.2 y 5.1; Goodfellow et al., 2016,
  *Deep Learning*, sec. 5.3), y más para el QAT, que se queda con la mejor de sus épocas,
  que para el PTQ, que no elige nada.

  **Modelos finales** (`--final A_PTF_final --holdout-groups ...`): comprime un modelo de
  `train_final.py`, que no tiene partición de validación. Se entrena y calibra con su
  `train_full.txt`; las etapas que entrenan se quedan con la última época (las épocas se
  fijan a partir de los folds, igual que `train_final.py` fija su época de corte). Las
  épocas del **QAT** se toman solas de los folds: la mediana de la época que eligió cada
  fold del grupo comprimido con la misma configuración (Goodfellow et al., 2016, sec. 7.8,
  algoritmo 7.2); `--qat-epochs N` la reemplaza. Por eso hay que comprimir primero los folds
  (`--folder-id <grupo> --folds`, mismo `--imgsz` y técnicas). Cada etapa se mide en el
  **holdout común** de la comparación de `--holdout-groups`, que es el conjunto principal (el
  de las métricas finales, comparable con los folds), y aparte en el **conjunto de prueba**
  (`correct-labels/test`) si la máquina lo tiene, construidos con las mismas funciones de
  `compare_models.py`.
  Ninguno de los dos decide nada; el id del holdout queda en el reporte para cruzarlo con el
  de `compare_models.py --final`.

  `--folder-id` acepta un grupo completo (`A_192_PTF`) y `--folds` sin valores comprime
  todos los folds de cada ejecución, saltando los que ya tienen `report.json` medido en el
  holdout (los medidos en la validación por una versión anterior se rehacen), y termina con
  media ± desviación estándar entre ejecuciones (la regla de `cv_stats.py`). En una receta
  con QAT agrega la diferencia pareada QAT − PTQ de cada fold (el mismo grafo antes y
  después del QAT, en las mismas imágenes) y en cuántos folds ganó el QAT (Bouthillier et
  al., 2021, MLSys).

  **Dónde queda**: `Compressed_models/<base>/<base>_<imgsz>px_<siglas>/`, donde `<base>` es
  el modelo entrenado que se comprimió (`A_192_PTF_1_fold0`, o `A_PTF_final` para un final) y
  reúne todas sus versiones comprimidas. Las siglas dicen qué técnicas se usaron, en este orden:
  `PTQ` o `QAT`, luego `P` (*pruning*) y `KD` (*knowledge distillation*), separadas por `_`
  (`BASE` si no se aplicó ninguna); por ejemplo, `A_PTF_final/A_PTF_final_640px_PTQ/`. Cómo se
  aplicaron (ratio, épocas, *student*, precisión, calibración, el modelo base, la receta de
  *fine-tuning*) queda en su `compression.json`, que se escribe primero. Dos ejecuciones con
  distinta configuración nunca comparten carpeta: la segunda va a `..._v2`. Las carpetas del
  formato antiguo se migran con `migrate_compressed.py --apply`. En el clúster, `bash
  job_compress.sh <sufijo> ...` nombra el *job* (y sus logs) `tmls_comp_<sufijo>`.

  Cada etapa deja un checkpoint de Ultralytics en `work/` y se mide; el `.espdl` sale del
  último, así que lleva todas las técnicas de la receta. Su mAP se mide en el PC con el
  `val()` de Ultralytics sobre la simulación de esp-ppq, que es bit a bit lo que calcula la
  placa (`Model::test()` lo comprueba al arrancar). Las etapas que entrenan necesitan GPU
  (`--device 0`).

  **Desplegable** significa que la placa lo puede correr: esp-ppq escribió el `.espdl` y cabe
  en la flash que queda para el modelo (`FLASH_FOR_MODEL`, ~6,7 MB). La calidad no decide
  nada: `report.json` guarda en `quantization_quality` cuánto pierde el `.espdl` frente a los
  pesos en punto flotante de los que salió, en las mismas imágenes (mAP50 y mAP50-95, la caída
  y la fracción que conserva, también en la vista de cámara), y si conserva al menos el 99 %
  del mAP50-95 en punto flotante, el criterio de MLPerf Inference (Reddi et al., 2020, ISCA,
  sec. III-B), solo como referencia. Los umbrales publicados son reglas de *benchmarks* para
  sus propios modelos, no una prueba de despliegue para esta tarea. Un `.espdl` roto se ve
  como un colapso del mAP, y en la placa `Model::test()` comprueba que calcula lo mismo que la
  simulación. Hasta el 2026-11-20 también decidía una correlación mínima (0,75) de los mapas
  crudos con el modelo en punto flotante; se dejó como diagnóstico porque la dominan los logits
  del fondo, cambia con la versión de Ultralytics y rechazó modelos sin pérdida de mAP.
* **`deploy_to_arduino.py`** — Prepara `Arduino/ship_detector/` para un modelo comprimido.
  La placa corre el `.espdl` tal como lo escribió esp-ppq, byte a byte. Lee del grafo
  `.native` que esp-ppq guarda al lado la entrada, los seis mapas de salida y sus
  exponentes, revisa la geometría y que quepa en la flash, y genera
  `model_config.h` y `model_data.h`. Con `--upload` compila y flashea con el `arduino-cli`
  del Arduino IDE 2; desde WSL usa el instalado en Windows a través de `/mnt/c`, sin pasar el
  USB a WSL. La placa por defecto es
  `esp32:esp32:XIAO_ESP32S3:PSRAM=opi,PartitionScheme=max_app_8MB` (`--fqbn` para cambiarla,
  `--port` si hay más de un ESP32 conectado). Con `--monitor` queda mostrando la salida serie
  de la placa al terminar la subida (solo, sin desplegar nada, también sirve). Si COM7 está
  ocupado por el monitor serie del Arduino IDE, `--upload` lo cierra y reintenta. Al salir del
  monitor con Ctrl+C la placa entra en deep sleep para no seguir calentándose (RESET la
  despierta; `--keep-running` la deja funcionando). `--upload --profile` imprime al arrancar
  la latencia de cada módulo según ESP-DL. El WiFi se configura en
  `Arduino/ship_detector/secrets.h` (copia de `secrets.h.example`, fuera de git).
* **`board_check.py`** — Compara la placa con el PC sobre el mismo grafo flasheado: que la
  entrada del modelo es el cuadro de la cámara (el PC replica el preprocesamiento de ESP-DL)
  y que la placa calcula los seis mapas igual que esp-ppq. `--offline` simula la placa en el
  PC sin flashear nada.
* **`upload_compressed.py`**, **`download_compressed.py`** — Llevan `Compressed_models/` a su
  propio repo de Hugging Face, separado del de modelos entrenados, con el mismo árbol bajo el
  grupo del run de origen: `<grupo>/<base>/<modelo>.zip` más un `compressed_index.json` por
  grupo con el `report.json` de cada uno. `--base A_PTF_final` sube o baja todas las versiones
  comprimidas de ese modelo, `--run A_192_PTF_1` todo lo de ese run (todos sus folds),
  `--group` grupos completos y `--folders` modelos sueltos (al subir, también patrones). Al
  subir, `--techniques PTQ QAT_P_KD`, `--imgsz`, `--folds`/`--finals-only` y
  `--deployable-only` acotan la selección, y `--dry-run` muestra la lista sin subir nada (no
  necesita token). `--no-work` sube solo
  `report.json`, el `.espdl` y su `.native`, sin los checkpoints intermedios. `download_compressed.py
  --list` muestra px, mAP50 y correlación (solo diagnóstico) de lo que hay en el repo sin bajar nada, y lo bajado
  conserva sus fechas para que `deploy_to_arduino.py --latest` siga eligiendo el más reciente.

---

## Preparación del dataset (`Auxiliar/Datasets/`)

El dataset etiquetado tiene dos particiones, cada una en `correct-labels/<split>` y
`uncorrect-labels/<split>`:

* **train**: las fuentes con que se entrena y se hacen los folds, `video N` (`dsY`) y
  `public N` (`dsP`).
* **test**: fuentes nuevas que ningún run entrena ni valida, `source N` (`dsT{n}`, sin
  distinguir origen). `fold_pipeline.py` se niega a entrenar si encuentra un `dsT` en el
  pool. Solo deben entrar fuentes nuevas, nunca una ya usada en train: los modelos
  entrenados ya la vieron.

Los scripts que tocan el dataset aceptan `--split train|test` (train por defecto). Los
runs entrenados antes de la partición guardaron rutas a `correct-labels/images`;
`project_paths.relocate_dataset_path` las traduce a `correct-labels/train/images`, así
que siguen funcionando sin reescribir sus listas. **`migrate_test_split.py`** pasa un PC
o el clúster al nuevo layout (una vez por máquina, sin jobs corriendo; `--dry-run`
muestra lo que haría): mueve los archivos una carpeta abajo sin renombrarlos y escribe
los `classes.json` de las fuentes públicas con el mapa que tenían en el código.

* **`frames_split.py`** — Extrae frames clave de un video: detecta el cambio real entre
  frames y toma el frame donde ocurre un cambio significativo; si no hay cambios, toma
  una imagen cada `n` frames.

* **`label_converter.py`** — Adapta los datasets públicos al esquema del proyecto.
  Renombra imágenes y labels con los prefijos `dsY{n}` (video aéreo de YouTube), `dsP{n}`
  (dataset público) y `dsT{n}` (test) para evitar colisiones, mapea las clases y elimina
  las que no interesan, crea labels vacíos para las imágenes sin anotación (que luego
  son el "fondo" del pipeline) y segmenta en escenas, produciendo los nombres
  `dsXN-M_...` de los que depende el agrupamiento. Mueve los pares aprobados a
  `correct-labels/<split>`. `--source dsP1` o `--source "public 2"` convierte solo esa
  fuente. Los videos usan un mapa fijo (0 barco, 1 descartar la imagen, 2 cambio de
  escena); cada fuente pública o de test lee el `classes.json` de su carpeta y, si no lo
  tiene o sus labels usan una clase que no lista, pregunta qué hacer con cada clase
  (barco, eliminar la caja o descartar la imagen; muestra el nombre de la clase si la
  carpeta trae el `data.yaml` de Roboflow) antes de tocar ningún archivo, y guarda las
  respuestas. Antes de mover nada busca además copias de esas imágenes en la otra
  partición (`duplicates.py`) y, si una imagen de test está en train o al revés,
  pregunta si seguir. El registro de las fuentes convertidas queda en
  `correct-labels/<split>/sources.json`.

* **`duplicates.py`** — Busca copias de imágenes entre particiones: exactas (mismo md5)
  y cercanas (la misma foto recomprimida, redimensionada, volteada o rotada 90°). Cada
  imagen se reduce a una miniatura de 16×16 sin su fondo suave (la miniatura menos una
  copia muy desenfocada), para que el degradado del mar no haga parecidas fotos
  distintas, y dos imágenes son copia si la similitud coseno de sus miniaturas, en la
  mejor de sus 8 rotaciones y volteos, es al menos `--min-similarity` (0,95, calibrado
  sobre el pool: las copias reales dan ~0,99 y el par más parecido de fotos distintas,
  dos barcos fotografiados de costado, 0,932). Compara
  contra la otra partición (la fuga que importa), contra las demás fuentes de la misma
  y, en test, dentro de cada fuente (las copias aumentadas de Roboflow de un mismo
  original se cuentan aparte). Escribe todos los pares en
  `Dataset/labeled/duplicates_<split>.tsv`. No detecta recortes ni rotaciones de pocos
  grados: no encontrar nada es evidencia, no prueba.

* **`dataset_inventory.py`** — Inventario y estadísticas del dataset por fuente.
* **`bbox_viewer.py`** — Visor de imágenes con sus bounding boxes.
* **`clean_filenames.py`** — Sanea nombres de archivo.
* **`merge_labels.py`**, **`remove_class_UL.py`**, **`mismatch_UL.py`** — Fusión de labels,
  eliminación de clases y detección de desajustes imagen/label.
* **`reset_ids.py`** — Renumera los IDs `dsY`/`dsP`/`dsT` y cierra huecos de forma consistente.
* **`remove_source.py`**, **`return_sources.py`** — Quita una fuente completa del dataset
  o la devuelve a su lugar original.
* **`resize_dataset.py`** — Redimensiona el dataset.
* **`download_dataset.py`**, **`upload_dataset.py`** — Transferencia del dataset (repo en
  `Auxiliar/hf_hub.py`), un zip por partición (`correct-labels-train.zip`,
  `correct-labels-test.zip`; `--split` elige una). El dataset de antes de la partición
  es el tag `pre-test-split` del repo.
* **`eda_dataset.ipynb`** — Análisis exploratorio.

---

## Cómo se usa

```bash
# 1. Ver qué folds produciría una configuración, antes de gastar GPU
cd Auxiliar/Models
python simulate_folds.py --seed 12345 --bg-ratio 0.2

# 2. Ver si la distribución es estable o depende del azar
python simulate_folds.py --trials 200 --seed 99

# 3. Entrenar
cd ../../Trainings
python train_YOLO.py --epochs 300 --patience 10 --workers 6 \
    --background-ratio 0.2 --online-augment --training-id A_PT_1 --seed 12345

# 4. Varias corridas con semillas distintas (lo que usa job_training.sh)
python multi_train.py train_YOLO.py --n-runs 5 --base-name A_PT \
    --epochs 300 --patience 10 --workers 6 --background-ratio 0.2 --online-augment

# 5. Modelo final: la configuración ganadora sobre todos los datos de uno de sus runs
python train_final.py --group A_PTF --data-from A_PTF_2 \
    --epochs 300 --workers 8 --background-ratio 0.2 --online-augment

# 6. Verificarlo en el holdout común, junto a los grupos con que se eligió
cd ..
python Auxiliar/Models/compare_models.py --compare-all --exclude FYT NANP_PT --final A_PTF_final
```

`train_YOLO.py`, `train_final.py` y `multi_train.py` se ejecutan desde `Trainings/`;
`simulate_folds.py` e `inspect_fold.py` desde `Auxiliar/Models/`. Las rutas por
defecto son relativas a esos directorios.

### Opciones que conviene conocer

* **`--background-ratio`** — proporción objetivo de imágenes de fondo (sin barcos).
  `auto` reproduce la proporción del dataset crudo, que el recorte por fuente
  distorsiona. Un float fija un objetivo explícito.
* **`--exclude-sources`** — deja fuera fuentes del pool antes de todo lo demás: un tipo
  completo, `dsY` (video) o `dsP` (públicos), y/o fuentes sueltas (`dsP0 dsY5`). Sin la
  opción los folds son los mismos de siempre; con ella no son comparables con corridas que
  usaron esas fuentes. Quitar una dsY cambia el tope del balanceo (la media de las dsY que
  quedan). Sin ninguna dsY no se recorta nada y no queda ninguna imagen de fondo (dsP no
  tiene): se permite, con advertencias. Queda en `train_config.json` y en `check_model.py`;
  pruébala antes con `simulate_folds.py --exclude-sources ...`.
* **`--split-method`** — `stratified_group` (por defecto) evita que las
  augmentaciones de un mismo frame caigan a ambos lados del split. `balanced` reparte
  los grupos de forma determinista para igualar fuentes, densidad y fondo entre folds,
  e ignora `--seed`.
* **`-v` / `--verbose`** — el reporte muestra resúmenes por etapa; con esta opción añade
  el detalle por grupo y por estrato (cientos de líneas en el dataset completo).
* **`--preprocessing {v1,v2,v3}`** — versión del preprocesado; cada una produce folds
  distintos para la misma `--seed`. `v3` (por defecto) adapta los intervalos de
  densidad de cada fuente a lo que el split puede repartir, según sus grupos. `v2` usa
  los intervalos fijos 1-2 / 3-6 / 7+ (corridas `A_PTv2_*`). `v1` es el preprocesado
  anterior a la unificación (`A_PT_*`, `NA_PT_*`, `A_PTv3_*`) y necesita además
  `PYTHONHASHSEED=0`, porque no era reproducible por sí solo.
* **`--legacy-preprocessing`** — alias de `--preprocessing v2`, la versión previa a `v3`.
  Antes equivalía a `v1`: para replicar esas corridas usa ahora `--preprocessing v1`.
* **`--resume`** — termina un entrenamiento interrumpido (p. ej. por el límite de tiempo
  de SLURM) en vez de repetirlo. Se relanza **el mismo comando** agregando `--resume`;
  en `multi_train.py` / `job_training.sh` se aplica a todas las corridas: las corridas y
  folds terminados se saltan, el fold interrumpido continúa desde su `weights/last.pt`
  (con optimizador, EMA y contador de early stopping) y lo que no alcanzó a empezar se
  entrena desde cero. La semilla se lee de la corrida original, así que los folds se
  regeneran idénticos; si los argumentos de entrenamiento o los folds regenerados no
  coinciden con los de la corrida, aborta en vez de mezclar configuraciones.
