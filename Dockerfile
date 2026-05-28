# استخدام نسخة خفيفة من نظام Ubuntu
FROM ubuntu:latest

# تثبيت المترجم ومكتبة OpenMP و OpenCV
RUN apt-get update && apt-get install -y \
    build-essential \
    libomp-dev \
    libopencv-dev \
    opencv-data \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# تحديد مجلد العمل داخل الحاوية
WORKDIR /app

# نسخ ملفات الكود إلى الحاوية
COPY . /app

# أمر افتراضي لإبقاء الحاوية تعمل
CMD ["bash"]