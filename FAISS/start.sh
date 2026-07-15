#!/bin/bash
# run_service.sh

# Добавьте в начало скрипта
echo "Запуск из: $(pwd)"
echo "Пользователь: $(whoami)"
echo "Время: $(date)"

echo "🧹 Очистка предыдущих контейнеров..."
docker stop faiss-service 2>/dev/null
docker rm faiss-service 2>/dev/null

echo "🔨 Сборка образа..."
#docker build -t faiss-service .

echo "📁 Создание папки для данных..."
mkdir -p $(pwd)/data

echo "🚀 Запуск контейнера..."
docker run -d \
  -p 8000:8000 \
  --name faiss-service \
  -v $(pwd)/data:/app/data \
  faiss-service

echo "⏳ Ожидание запуска сервиса (30 секунд)..."
sleep 30

#echo "🏥 Проверка здоровья..."
#if command -v curl &> /dev/null; then
#   curl -s http://localhost:8000/health/ && echo "✅ Сервис работает!" || echo "❌ Сервис не запустился"
#else
#    echo "❓ curl не установлен, проверьте вручную: http://localhost:8000/health/"
#fi



echo "🏥 Проверка здоровья..."
if command -v curl &> /dev/null; then
    # Сохраняем ответ curl и код возврата отдельно
    response=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health/)
    exit_code=$?

    if [ $exit_code -eq 0 ] && [ "$response" = "200" ]; then
        echo "✅ Сервис работает! HTTP статус: $response"
    else
        echo "❌ Проблема с сервисом. Код curl: $exit_code, HTTP статус: $response"
        echo "🔍 Проверьте логи: docker logs faiss-service"
    fi
else
    echo "❓ curl не установлен, проверьте вручную: http://localhost:8000/health/"
fi

echo ""
echo "📚 Документация API: http://localhost:8000/docs"
echo "🔍 Логи: docker logs -f faiss-service"