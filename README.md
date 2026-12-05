# Car Condition Classifier

Мульти-лейбл классификатор на PyTorch для определения состояния автомобиля по фото: clean/dirty и intact/damaged.

## Быстрый старт
1. Установите зависимости: `pip install -r requirements.txt`
2. Положите изображения в `data/images/` и создайте `data/labels.csv` (см. labels_example.csv).
3. Тренировка:  
   `python src/train.py --data_csv data/labels.csv --images_dir data/images --output_dir models/` 
4. Демо:  
   `streamlit run app/app_streamlit.py`

## Детекция повреждений (YOLOv5)

В `data/` лежит размеченный датасет в формате YOLO: 194 фото для обучения, 20 для валидации и 20 для теста, классы `dent`, `dirt`, `scratch` (вмятина, грязь, царапина). Описание — в `data/data.yaml`.

YOLOv5 в репозиторий не входит, его нужно склонировать в корень проекта (пути в `data.yaml` рассчитаны на это):

```bash
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt
python train.py --data ../data/data.yaml --weights yolov5s.pt --img 640 --epochs 50
```

## Лицензии
Используйте только разрешённые датасеты и замазывайте номера.

## Ограничения
Модель чувствительна к освещению и ракурсу. Используйте как подсказку, а не окончательное решение.
