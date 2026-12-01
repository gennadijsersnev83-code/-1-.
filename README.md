# ChatAI V7

Серверная версия трансформера с непрерывным обучением.

## Запуск

```bash
python -m pip install -r requirements.txt
python server.py
```

Откройте `http://localhost:5000`.

Обучение выполняется отдельным процессом Flask и продолжает работать независимо от состояния вкладки браузера.

## Конфигурация

- Словарь: 1500 токенов;
- Размерность эмбеддингов: 128;
- Attention heads: 4;
- FFN: 512;
- Transformer layers: 3;
- Контекст: 256 токенов;
- Примерно 1 миллион параметров.

Состояние сохраняется в каталоге `data/` в `model.pt` и `pairs.json`.

## API

- `POST /api/pairs` — добавить пары;
- `GET /api/pairs` — получить пары;
- `DELETE /api/pairs` — очистить пары;
- `POST /api/train` — запустить обучение;
- `POST /api/stop` — остановить обучение;
- `GET /api/status` — статус и прогресс;
- `POST /api/chat` — получить ответ;
- `GET /api/model/download` — скачать PyTorch-модель.
